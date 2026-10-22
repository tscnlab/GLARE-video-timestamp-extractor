"""Screen one CPU tuning axis at a time using sequential, fresh Python processes."""

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .batch import THREAD_ENVIRONMENT, discover_videos
from .cli import build_parser as extraction_parser
from .comparison import compare_bundles, verified_manifest
from .extraction import DEFAULT_CPU_THREADS, validate_cpu_options, validate_options, write_json
from .provenance import get_provenance, runtime_metadata


BASELINE = {"cpu_threads": DEFAULT_CPU_THREADS, "batch_size": 32, "enable_mkldnn": False}


def build_parser():
    """Describe sweep controls; other options are validated by the extractor CLI."""
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Also accepts extractor options such as --input, --recursive, --roi and --test-duration-frames. "
               "See extract_video_timestamps.py --help. Exactly one video and an explicit frame limit are required.")
    parser.add_argument("--sweep", required=True, choices=("threads", "batch-size", "mkldnn"))
    parser.add_argument("--output-folder", required=True, type=Path, help="New benchmark root; existing folders are rejected.")
    parser.add_argument("--repeats", type=int, default=1, help="Repetitions per candidate (default: 1; use 3 for finalists).")
    parser.add_argument("--seed", type=int, default=0, help="Seed for reproducibly shuffled candidate order (default: 0).")
    parser.add_argument("--reference-folder", type=Path, help="Optional compatible reference bundle; otherwise create a 10-thread/batch-32/MKL-DNN-off reference.")
    parser.add_argument("--inherit-thread-env", action="store_true",
                        help="Keep inherited native thread limits instead of aligning them with each trial's CPU thread count.")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--unbound-screening", action="store_true",
                           help="Explicitly screen without requiring a restricted affinity mask; record inherited affinity and retain all correctness checks.")
    placement.add_argument("--max-affinity-cpus", type=int,
                           help="Require a verifiable affinity mask within this CPU budget before starting OCR (bound-mode Slurm jobs).")
    return parser


def validate_affinity(max_cpus, required_threads):
    """Check scheduler binding without setting or silently narrowing affinity.

    Called only when an explicit CPU budget is supplied. Reject unsupported
    platforms, unrestricted masks and budgets too small for the reference or
    candidates, so a misconfigured allocation cannot produce misleading runs.
    """
    if max_cpus < 1:
        raise ValueError("max-affinity-cpus must be positive")
    try:
        available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError) as error:
        raise ValueError("Cannot verify CPU affinity on this platform") from error
    if available > max_cpus:
        raise ValueError(f"CPU affinity permits {available} logical CPUs, expected at most {max_cpus}. "
                         "Check Slurm CPU binding; no OCR was started.")
    if available < required_threads:
        raise ValueError(f"CPU affinity permits {available} logical CPUs, but the reference/candidates request "
                         f"{required_threads} inference threads. Request a larger CPU budget.")


def trial_plan(sweep, cpu_threads, batch_size, enable_mkldnn, repeats, seed):
    """Return a seeded one-factor schedule; never generate a Cartesian grid."""
    settings = {"cpu_threads": cpu_threads, "batch_size": batch_size, "enable_mkldnn": enable_mkldnn}
    axis, values = {"threads": ("cpu_threads", (1, 2, 4, 8)),
                    "batch-size": ("batch_size", (16, 32, 64, 128)),
                    "mkldnn": ("enable_mkldnn", (False, True))}[sweep]
    rng = random.Random(seed)
    plan = []
    for repeat in range(1, repeats + 1):
        candidates = [{**settings, axis: value} for value in values]
        rng.shuffle(candidates)
        plan.extend({"repeat": repeat, "settings": candidate} for candidate in candidates)
    return plan


def run_trial(arguments, folder, settings, inherit_thread_env):
    """Run exactly one extractor process, log all output, and return its timings.

    The subprocess inherits the current interpreter/container/affinity. Native
    thread limits are changed only in its copied environment, never globally.
    Parent-observed wall time includes Python startup; extraction timings remain
    separately available in the trial's usual manifest and batch summary.
    """
    folder.mkdir()
    environment = os.environ.copy()
    if not inherit_thread_env:
        environment.update({key: str(settings["cpu_threads"]) for key in THREAD_ENVIRONMENT})
    command = [sys.executable, str(Path(__file__).resolve().parents[1] / "extract_video_timestamps.py"),
               *arguments, "--output-folder", str(folder / "exports"),
               "--cpu-threads", str(settings["cpu_threads"]), "--batch-size", str(settings["batch_size"]),
               "--mkldnn" if settings["enable_mkldnn"] else "--no-mkldnn"]
    started = time.perf_counter()
    with (folder / "run.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment, check=False)
    process_wall = time.perf_counter() - started
    if result.returncode:
        raise RuntimeError(f"Extractor exited {result.returncode}; inspect {folder.name}/run.log")
    summary = json.loads((folder / "exports" / "batch_summary.json").read_text())
    if summary["errors"] or len(summary["exports"]) != 1 or summary["exports"][0]["reused"]:
        raise RuntimeError(f"Expected exactly one fresh successful export; inspect {folder.name}/run.log")
    exported = summary["exports"][0]
    bundle = folder / "exports" / exported["output_bundle"]
    manifest = verified_manifest(bundle)
    options = manifest["runtime"].get("ocr_backend_options", {})
    mode = options.get("resolved_run_mode")
    metrics = {
        "process_wall_seconds": process_wall, "extraction_wall_seconds": exported["wall_seconds"],
        "frames_per_second": exported["frames_per_second"],
        "mean_process_cpu_cores": exported["mean_process_cpu_cores"],
        "frame_count": exported["frame_count"], "performance": manifest["performance"],
        "ocr_backend_options": options,
        "mkldnn_effective": mode.startswith("mkldnn") if isinstance(mode, str) else None,
        "qc_quality_status": json.loads((bundle / "qc.json").read_text())["quality_status"],
    }
    return bundle, metrics


def summarize_trials(trials):
    """Return median timings per candidate, keeping failures/differences visible."""
    groups = {}
    for trial in trials:
        key = tuple(sorted(trial["settings"].items()))
        groups.setdefault(key, []).append(trial)
    candidates = []
    for key, runs in groups.items():
        completed = [item for item in runs if item["status"] == "completed"]
        settings = dict(key)
        candidates.append({
            "settings": settings, "completed_runs": len(completed), "failed_runs": len(runs) - len(completed),
            "correctness_statuses": [item["comparison"]["status"] for item in completed],
            "all_outputs_identical": len(completed) == len(runs) and all(
                item["comparison"]["status"] == "identical" for item in completed),
            "mkldnn_confirmed": all(item["metrics"]["mkldnn_effective"] is True for item in completed)
                                if settings["enable_mkldnn"] and completed else None,
            "median_extraction_wall_seconds": statistics.median(
                item["metrics"]["extraction_wall_seconds"] for item in completed) if completed else None,
            "median_frames_per_second": statistics.median(
                item["metrics"]["frames_per_second"] for item in completed) if completed else None,
            "median_process_wall_seconds": statistics.median(
                item["metrics"]["process_wall_seconds"] for item in completed) if completed else None,
        })
    return candidates


def main(arguments=None):
    """Run a bounded one-video sweep, retaining every result and correctness diff.

    Return nonzero for extraction failures or any non-identical scientific
    artifacts (including confidence-only changes requiring manual review).
    Unsupported MKL-DNN requests are not silently retried with different flags.
    """
    parser = build_parser()
    args, forwarded = parser.parse_known_args(arguments)
    options = extraction_parser().parse_args([*forwarded, "--output-folder", str(args.output_folder)])
    if options.workers != 1:
        parser.error("CPU tuning measures one video process; use --workers 1")
    if args.repeats < 1 or options.device != "cpu" or options.overwrite:
        parser.error("Use --repeats >= 1, --device cpu, and no --overwrite")
    if options.test_duration_frames is None:
        parser.error("Set --test-duration-frames explicitly to bound screening cost")
    schedule = trial_plan(args.sweep, options.cpu_threads, options.batch_size, options.enable_mkldnn,
                          args.repeats, args.seed)
    try:
        validate_cpu_options(options.cpu_threads, options.enable_mkldnn)
        if args.max_affinity_cpus is not None:
            budgets = [item["settings"]["cpu_threads"] for item in schedule]
            if args.reference_folder is None:
                budgets.append(BASELINE["cpu_threads"])
            validate_affinity(args.max_affinity_cpus, max(budgets))
        digits = options.fraction_digits if options.fraction_digits == "auto" else int(options.fraction_digits)
        validate_options(options.roi, options.scale, options.batch_size, options.min_confidence,
                         digits, options.test_start_frame, options.test_duration_frames)
        jobs = discover_videos(options.input, args.output_folder, options.recursive)
        if len(jobs) != 1:
            raise ValueError("CPU screening requires exactly one video")
        if args.reference_folder:
            verified_manifest(args.reference_folder)
        args.output_folder.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    report = {"sweep": args.sweep, "seed": args.seed, "repeats": args.repeats, "schedule": schedule,
              "max_affinity_cpus": args.max_affinity_cpus,
              "cpu_placement_policy": ("unbound_screening" if args.unbound_screening else
                                       "affinity_checked" if args.max_affinity_cpus is not None else "inherited"),
              "native_thread_policy": "inherit" if args.inherit_thread_env else "match_cpu_threads",
              "source_video_file": jobs[0][0].name,
              "test_start_frame": options.test_start_frame, "test_duration_frames": options.test_duration_frames,
              "extractor_release": get_provenance(), "runtime": runtime_metadata(),
              "complete": False, "trials": []}
    if args.unbound_screening:
        print("CPU placement: unbound screening; no affinity limit enforced. "
              "Inherited affinity is recorded; scientific comparisons remain strict.", flush=True)
    report_path = args.output_folder / "benchmark_summary.json"
    write_json(report_path, report)
    reference = args.reference_folder
    if reference is None:
        print("Creating serial correctness reference (10 threads, batch 32, MKL-DNN off)", flush=True)
        try:
            reference, metrics = run_trial(forwarded, args.output_folder / "reference", BASELINE, args.inherit_thread_env)
            report["reference"] = {"settings": BASELINE, "bundle": reference.relative_to(args.output_folder).as_posix(),
                                   "metrics": metrics}
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            report["reference_error"] = str(error)
            write_json(report_path, report)
            print(f"Reference failed: {error}", file=sys.stderr)
            return 1
    else:
        report["reference"] = {"supplied": True, "bundle_name": reference.name}
    write_json(report_path, report)
    for index, planned in enumerate(schedule, start=1):
        folder = args.output_folder / f"trial-{index:03d}"
        settings = planned["settings"]
        print(f"[{index}/{len(schedule)}] repeat {planned['repeat']}: {settings}", flush=True)
        trial = {**planned, "folder": folder.name}
        try:
            bundle, metrics = run_trial(forwarded, folder, settings, args.inherit_thread_env)
            comparison = compare_bundles(reference, bundle)
            trial.update({"status": "completed", "metrics": metrics, "comparison": comparison})
            print(f"  {metrics['frames_per_second']:.2f} frames/s; correctness: {comparison['status']}", flush=True)
            if settings["enable_mkldnn"] and metrics["mkldnn_effective"] is not True:
                print("  WARNING: MKL-DNN requested but not confirmed active; inspect backend metadata/log", flush=True)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            trial.update({"status": "failed", "error": str(error)})
            print(f"  FAILED: {error}", file=sys.stderr, flush=True)
        report["trials"].append(trial)
        write_json(report_path, report)
    report["complete"] = True
    report["candidates"] = summarize_trials(report["trials"])
    report["all_trials_identical"] = all(item["status"] == "completed" and
                                          item["comparison"]["status"] == "identical" for item in report["trials"])
    write_json(report_path, report)
    print(f"Benchmark report: {report_path}", flush=True)
    return 0 if report["all_trials_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
