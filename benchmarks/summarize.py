"""Render recorded benchmark JSON as Markdown; never rerun OCR or change data."""

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path


def number(value, digits=2):
    """Format an optional recorded measurement without inventing missing data."""
    return "—" if value is None else f"{value:.{digits}f}"


def table(headers, rows):
    """Return a Markdown table from printable headers and rows."""
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def trial_row(label, settings, runs, statuses):
    """Summarize one setting's completed measurements and explicit failures."""
    metrics = [run["metrics"] for run in runs if run.get("metrics")]
    times = [item["extraction_wall_seconds"] for item in metrics]
    rates = [item["frames_per_second"] for item in metrics]
    memory = [item["performance"]["process_lifetime_peak_rss_bytes"] / 1024**3
              for item in metrics if item.get("performance", {}).get("process_lifetime_peak_rss_bytes")]
    modes = sorted({item.get("ocr_backend_options", {}).get("resolved_run_mode") or "unrecorded"
                    for item in metrics})
    median = statistics.median(times) if times else None
    spread = f"{number(min(times))}–{number(max(times))}" if times else "—"
    return [label, settings.get("cpu_threads", "—"), settings.get("batch_size", "—"),
            "on" if settings.get("enable_mkldnn") else "off", ", ".join(modes) or "—",
            f"{len(metrics)}/{len(runs)}", number(median), spread,
            number(statistics.median(rates) if rates else None), number(max(memory) if memory else None),
            ", ".join(sorted(set(statuses))) or "—"]


def render_report(exports_root):
    """Return Markdown for all saved CPU sweeps, validation and baseline profiles.

    exports_root is the local archived exports directory. Tables use stored
    timings/comparisons; this function neither accepts confidence differences
    automatically nor claims to repeat the scientific artifact audit.
    """
    root = Path(exports_root)
    paths = sorted([*root.glob("*/benchmark_summary.json"), *root.glob("*/validation_summary.json")])
    if not paths:
        raise ValueError(f"No benchmark/validation summaries found under {root}")
    headers = ["Run", "Threads", "Batch", "MKL request", "Resolved mode", "Completed",
               "Median seconds", "Range seconds", "Median frames/s", "Max GiB", "Comparison"]
    sections = []
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        sections.extend([f"## {path.parent.name}",
                         f"Source: `exports/{path.parent.name}/{path.name}`. "
                         f"Summary SHA-256: `{hashlib.sha256(path.read_bytes()).hexdigest()}`."])
        runtime = report.get("runtime", {})
        manifest_path = path.parent / report.get("candidate", {}).get("bundle", "missing") / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        if not runtime:
            runtime = manifest.get("runtime", {})
        resource = runtime.get("resources", {})
        window = f"start {report.get('test_start_frame', 0)}, limit {report.get('test_duration_frames', 'none')} frames"
        sections.append(f"Sweep: **{report.get('sweep', 'full-video validation')}**; {window}. "
                        f"Complete: **{report.get('complete')}**. "
                        f"Repeats: {report.get('repeats', 1)}; seed: {report.get('seed', 'not randomized')}. "
                        f"Placement: `{report.get('cpu_placement_policy', 'legacy/unrecorded')}`. "
                        f"CPU: {resource.get('cpu_model', 'see bundle manifests')}.")
        release = report.get("extractor_release", manifest.get("extractor_release", {}))
        if release:
            sections.append(f"Source commit: `{release.get('git_commit', 'unrecorded')}`; "
                            f"dirty: `{release.get('working_tree_dirty', 'unrecorded')}`.")
        rows = []
        reference = report.get("reference", {})
        if reference.get("metrics"):
            rows.append(trial_row("reference", reference["settings"], [reference], ["reference only"]))
        if "trials" in report:
            groups = defaultdict(list)
            for run in report["trials"]:
                groups[tuple(sorted(run["settings"].items()))].append(run)
            for settings, runs in sorted(groups.items()):
                statuses = [run.get("comparison", {}).get("status", "failed") for run in runs]
                rows.append(trial_row("candidate", dict(settings), runs, statuses))
            failures = [run for run in report["trials"] if run.get("status") != "completed"]
            for run in failures:
                sections.append(f"Failure retained: `{run.get('folder')}` — {run.get('error', 'see run.log')}.")
        elif report.get("candidate", {}).get("metrics"):
            candidate = report["candidate"]
            rows.append(trial_row("candidate", candidate["settings"], [candidate], [report["comparison"]["status"]]))
        else:
            sections.append("**Incomplete validation:** no completed candidate is available; inspect the saved logs.")
        sections.append(table(headers, rows))
        comparisons = [run.get("comparison", {}) for run in report.get("trials", [])]
        if "comparison" in report:
            comparisons.append(report["comparison"])
        frames = [item.get("frame_timestamps", {}) for item in comparisons]
        deltas = [item["max_confidence_delta"] for item in frames if item.get("max_confidence_delta") is not None]
        if deltas:
            sections.append(f"Maximum recorded frame-confidence delta against the reference: **{max(deltas):.9g}**.")
        if any(item.get("status") == "incompatible" for item in comparisons):
            sections.append("**Preliminary timing evidence only:** this run has incompatible comparisons. "
                            "Changing Slurm-log provenance was diagnosed and fixed before subsequent jobs; "
                            "do not treat this run as a passed scientific comparison.")
        if report.get("sweep") == "mkldnn":
            sections.append("A request of on is not proof of activation: inspect the resolved-mode column, "
                            "especially for the Mac smoke tests.")
        if report.get("candidate", {}).get("metrics") and reference.get("metrics"):
            before, after = reference["metrics"], report["candidate"]["metrics"]
            sections.append(f"Full-video frames: **{after['frame_count']}**. "
                            f"Measured speedup: **{before['extraction_wall_seconds'] / after['extraction_wall_seconds']:.2f}×**. "
                            f"MKL-DNN confirmed: **{report.get('mkldnn_confirmed')}**.")
            sections.append(f"Model: `{manifest.get('extraction_config', {}).get('model_name', 'see manifest')}`. "
                            f"Python: `{runtime.get('python', 'unrecorded')}`. "
                            f"Packages: `{json.dumps(runtime.get('packages', {}), sort_keys=True)}`. "
                            f"SIF SHA-256: `{resource.get('container_sha256', 'unrecorded')}`.")

    profiles = []
    for path in sorted(root.glob("*/batch_summary.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        for exported in report.get("exports", []):
            if exported.get("reused"):
                continue
            profiles.append([path.parent.name, report.get("runtime", {}).get("resources", {}).get("cpu_model", "—"),
                             exported["frame_count"], number(exported["wall_seconds"]),
                             number(exported["frames_per_second"])])
    if profiles:
        sections.extend(["## Additional saved single-run profiles",
                         "These are not paired HPC tuning comparisons; hardware/storage and thread environments differ.",
                         table(["Folder", "CPU", "Frames", "Seconds", "Frames/s"], profiles)])
    return "\n\n".join(sections) + "\n"


def main():
    """Print regenerated Markdown for the R Markdown report or terminal review."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports-root", type=Path, default=Path(__file__).resolve().parents[1] / "exports")
    args = parser.parse_args()
    print(render_report(args.exports_root), end="")


if __name__ == "__main__":
    main()
