"""Discover video inputs and export independent, resumable per-video bundles."""

import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from .extraction import DEFAULT_CPU_THREADS, DEFAULT_MODEL, create_recognizer, extract_video, validate_cpu_options, write_json
from .performance import frames_per_second
from .provenance import get_provenance, require_release, runtime_metadata


VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".m4v", ".wmv"}
THREAD_ENVIRONMENT = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def visible_path(path, root):
    """Return whether a discovered relative path avoids hidden components."""
    return all(not part.startswith(".") for part in path.relative_to(root).parts)


def discover_videos(inputs, output_folder, recursive=False):
    """Return sorted (video, bundle-folder) pairs with collision checks.

    Participant videos map directly to output/<participant>/, without a video
    stem subfolder. Recursive folders preserve relative parent directories.
    Numeric single-participant folders/files retain the participant ID even
    when supplied directly. Generic top-level videos still use their stems.
    Resource forks/hidden paths and any output subtree are excluded. Different
    videos mapping to one bundle cause an error before extraction starts.
    """
    output = Path(output_folder).resolve()
    found = {}
    for value in inputs:
        source = Path(value).resolve()
        if source.is_file():
            if source.suffix.lower() not in VIDEO_EXTENSIONS or source.name.startswith("."):
                raise ValueError(f"Unsupported video input: {source.name}")
            relative = Path(source.parent.name if source.parent.name.isdigit() else source.stem)
            pairs = [(source, relative)]
        elif source.is_dir():
            iterator = source.rglob("*") if recursive else source.iterdir()
            pairs = []
            for path in iterator:
                if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS and visible_path(path, source):
                    resolved = path.resolve()
                    if output == resolved or output in resolved.parents:
                        continue
                    relative = path.relative_to(source).parent
                    if relative == Path("."):
                        relative = Path(source.name if source.name.isdigit() else path.stem)
                    pairs.append((resolved, relative))
        else:
            raise FileNotFoundError(f"Input not found: {source}")
        for video, relative in pairs:
            destination = output / relative
            previous = found.get(destination)
            if previous is not None and previous != video:
                raise ValueError(f"Two videos map to {destination}: {previous.name}, {video.name}. Each participant/session must contain one video; use separate input/output roots for multiple recordings.")
            found[destination] = video
    if not found:
        raise ValueError("No videos found. Use --recursive for nested participant folders.")
    return sorted(((video, destination) for destination, video in found.items()), key=lambda item: str(item[0]))


def extract_job(video, destination, output, provenance, options, *,
                recognizer_provider=None, model_already_loaded=False):
    """Return an export/error record for one video, with process-local timings.

    Inputs are resolved source/destination paths, the common output root,
    frozen provenance and extractor options. Only the video bundle is written;
    the coordinator alone owns the batch summary.
    """
    started, cpu_started = time.perf_counter(), time.process_time()
    try:
        manifest = extract_video(video, destination, provenance=provenance,
                                 recognizer_provider=recognizer_provider, **options)
        wall, cpu = time.perf_counter() - started, time.process_time() - cpu_started
        rate = None if manifest["reused"] else frames_per_second(manifest["decoded_frame_count"], wall)
        exported = {"source_video_file": video.name,
                    "output_bundle": destination.relative_to(output).as_posix(),
                    "frame_count": manifest["decoded_frame_count"], "reused": manifest["reused"],
                    "wall_seconds": wall, "process_cpu_seconds": cpu,
                    "mean_process_cpu_cores": cpu / wall if wall > 0 else None,
                    "frames_per_second": rate, "model_already_loaded": model_already_loaded,
                    "release_id": provenance["release_id"]}
        detail = "reused; no extraction benchmark" if manifest["reused"] else f"{rate:.2f} frames/s end-to-end"
        print(f"  completed in {wall:.2f} s; {detail}", file=sys.stderr, flush=True)
        return {"export": exported}
    except Exception as error:
        print(f"  ERROR: {error}", file=sys.stderr, flush=True)
        return {"error": {"source_video_file": video.name,
                          "output_bundle": destination.relative_to(output).as_posix(),
                          "wall_seconds": time.perf_counter() - started, "error": str(error)}}


def run_video_process(video, destination, output, run_folder, provenance, options):
    """Run one fresh CPU interpreter with child-only thread caps and private logs.

    Return the same export/error record as extract_job. Requests travel over
    stdin; result JSON and logs stay in this invocation's run directory. No
    native-library state or recognizer is shared between videos.
    """
    relative = destination.relative_to(output)
    log = run_folder / relative.with_name(relative.name + ".log")
    result_path = run_folder / relative.with_name(relative.name + ".result.json")
    log.parent.mkdir(parents=True, exist_ok=True)
    serialized = dict(options)
    if serialized.get("lamp_config") is not None:
        serialized["lamp_config"] = asdict(serialized["lamp_config"])
    if serialized.get("model_dir") is not None:
        serialized["model_dir"] = str(serialized["model_dir"])
    request = {"video": str(video), "destination": str(destination), "output": str(output),
               "result_path": str(result_path), "provenance": provenance, "options": serialized}
    environment = os.environ.copy()
    environment.update({key: str(options.get("cpu_threads", DEFAULT_CPU_THREADS)) for key in THREAD_ENVIRONMENT})
    # An absolute script path works for installed wheels and bound checkouts,
    # without relying on the working directory or an inherited PYTHONPATH.
    command = [sys.executable, str(Path(__file__).with_name("worker.py"))]
    started = time.perf_counter()
    try:
        with log.open("w", encoding="utf-8") as handle:
            process = subprocess.run(command, input=json.dumps(request), text=True,
                                     stdout=handle, stderr=subprocess.STDOUT,
                                     env=environment, check=False)
        if process.returncode:
            raise RuntimeError(f"Worker exited {process.returncode}; inspect {log.relative_to(output)}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if "export" not in result and "error" not in result:
            raise ValueError("Worker result contains neither an export nor an error")
        result.get("export", result.get("error"))["log"] = log.relative_to(output).as_posix()
        return result
    except (OSError, ValueError, RuntimeError) as error:
        return {"error": {"source_video_file": video.name,
                          "output_bundle": relative.as_posix(),
                          "wall_seconds": time.perf_counter() - started,
                          "log": log.relative_to(output).as_posix(), "error": str(error)}}


def extract_inputs(inputs, output_folder, *, recursive=False, workers=1, expected_videos=None,
                   require_released_checkout=False, recognizer_provider=None,
                   provenance=None, **options):
    """Export inputs serially or with bounded independent CPU video processes.

    Return a summary with successful exports and per-video errors. Existing
    matching bundles are reused without loading the model. A failed video does
    not discard completed exports; rerunning resumes from them. Per-video wall
    and process CPU timings include the complete extraction call and cleanup.
    Reuse checks are timed but never counted as fresh extraction throughput.
    workers=1 shares one lazy model; larger counts start fresh interpreters
    with capped native threads. expected_videos optionally guards discovery
    before any extraction/output is started.
    """
    batch_started = time.perf_counter()
    batch_cpu_started = time.process_time()
    validate_cpu_options(options.get("cpu_threads", DEFAULT_CPU_THREADS), options.get("enable_mkldnn", False))
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if expected_videos is not None and (isinstance(expected_videos, bool)
                                       or not isinstance(expected_videos, int) or expected_videos < 1):
        raise ValueError("expected_videos must be a positive integer")
    if workers > 1 and (recognizer_provider is not None or options.get("device", "cpu") != "cpu"):
        raise ValueError("Multiple workers require device cpu and no custom recognizer_provider; use workers=1 otherwise")
    provenance = provenance if provenance is not None else get_provenance()
    if require_released_checkout:
        require_release(provenance)
    jobs = discover_videos(inputs, output_folder, recursive)
    if expected_videos is not None and len(jobs) != expected_videos:
        raise ValueError(f"Expected {expected_videos} videos, discovered {len(jobs)}; no extraction started")
    active_workers = min(workers, len(jobs))
    budget = os.environ.get("SLURM_CPUS_PER_TASK")
    if workers > 1 and budget and active_workers * options.get("cpu_threads", DEFAULT_CPU_THREADS) > int(budget):
        raise ValueError("workers * cpu_threads exceeds SLURM_CPUS_PER_TASK; request more CPUs or reduce workers/threads")
    loaded = None

    def shared_recognizer():
        """Load once, only if at least one video actually needs OCR."""
        nonlocal loaded
        if loaded is None:
            loaded = recognizer_provider() if recognizer_provider else create_recognizer(
                options.get("device", "cpu"), options.get("model_name", DEFAULT_MODEL), options.get("model_dir"),
                cpu_threads=options.get("cpu_threads", DEFAULT_CPU_THREADS),
                enable_mkldnn=options.get("enable_mkldnn", False),
            )
        return loaded

    exports = []
    errors = []
    output = Path(output_folder).resolve()
    results = {}
    run_folder = None
    print(f"Discovered {len(jobs)} videos; up to {active_workers} active videos", file=sys.stderr, flush=True)
    if workers == 1:
        for index, (video, destination) in enumerate(jobs):
            print(f"[{index + 1}/{len(jobs)}] {video.parent.name}/{video.name}", file=sys.stderr, flush=True)
            results[index] = extract_job(video, destination, output, provenance, options,
                                         recognizer_provider=shared_recognizer,
                                         model_already_loaded=loaded is not None)
    else:
        output.mkdir(parents=True, exist_ok=True)
        runs = output / ".runs"
        runs.mkdir(exist_ok=True)
        run_folder = Path(tempfile.mkdtemp(prefix="run-", dir=runs))
        print(f"Per-video logs: {run_folder}", file=sys.stderr, flush=True)
        # These threads only supervise child interpreters. All decoding/OCR
        # and per-video state live in separate processes, never Python threads.
        with ThreadPoolExecutor(max_workers=active_workers) as pool:
            pending = {pool.submit(run_video_process, video, destination, output,
                                   run_folder, provenance, options): index
                       for index, (video, destination) in enumerate(jobs)}
            for future in as_completed(pending):
                index = pending[future]
                try:
                    results[index] = future.result()
                except Exception as error:
                    video, destination = jobs[index]
                    results[index] = {"error": {"source_video_file": video.name,
                                                "output_bundle": destination.relative_to(output).as_posix(),
                                                "error": f"Worker supervision failed: {error}"}}
                record = results[index].get("export", results[index].get("error"))
                status = "ERROR" if "error" in results[index] else "completed"
                print(f"[{len(results)}/{len(jobs)}] {record['output_bundle']}: {status}; log {record.get('log', 'unavailable')}",
                      file=sys.stderr, flush=True)
    # Stable discovery order, regardless of worker completion order.
    for index in sorted(results):
        if "export" in results[index]:
            exports.append(results[index]["export"])
        else:
            errors.append(results[index]["error"])
    summary = {"extractor_release": provenance, "exports": exports, "errors": errors,
               "runtime": runtime_metadata()}
    summary["execution"] = {
        "workers_requested": workers, "workers_used": active_workers,
        "cpu_threads_per_worker": options.get("cpu_threads", DEFAULT_CPU_THREADS),
        "native_thread_policy": "match_cpu_threads" if workers > 1 else "inherit",
        "discovered_video_count": len(jobs), "expected_video_count": expected_videos,
        "log_folder": run_folder.relative_to(output).as_posix() if run_folder else None,
        "input_inventory": [{"source_video_file": video.name,
                             "output_bundle": destination.relative_to(output).as_posix()}
                            for video, destination in jobs],
    }
    summary["performance"] = {
        "wall_seconds_before_summary_write": time.perf_counter() - batch_started,
        "process_cpu_seconds_before_summary_write": time.process_time() - batch_cpu_started,
        "process_cpu_scope": "coordinator_only" if workers > 1 else "extractor_process",
        "summed_video_process_cpu_seconds": sum(item["process_cpu_seconds"] for item in exports),
        "fresh_frame_count": sum(item["frame_count"] for item in exports if not item["reused"]),
        "reused_export_count": sum(item["reused"] for item in exports),
    }
    output.mkdir(parents=True, exist_ok=True)
    # Only the coordinator publishes this file; participant bundles remain
    # resumable even if the batch is interrupted before summary publication.
    staged_summary = output / ".batch_summary.json.tmp"
    write_json(staged_summary, summary)
    os.replace(staged_summary, output / "batch_summary.json")
    return summary
