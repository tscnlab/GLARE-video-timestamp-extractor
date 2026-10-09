"""Discover video inputs and export independent, resumable per-video bundles."""

import json
from pathlib import Path

from .extraction import create_recognizer, extract_video
from .provenance import get_provenance, require_release


VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".m4v", ".wmv"}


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


def extract_inputs(inputs, output_folder, *, recursive=False,
                   require_released_checkout=False, recognizer_provider=None,
                   provenance=None, **options):
    """Export file/folder inputs, share one OCR model, and retain batch errors.

    Return a summary with successful exports and per-video errors. Existing
    matching bundles are reused without loading the model. A failed video does
    not discard completed exports; rerunning resumes from them.
    """
    provenance = provenance if provenance is not None else get_provenance()
    if require_released_checkout:
        require_release(provenance)
    jobs = discover_videos(inputs, output_folder, recursive)
    loaded = None

    def shared_recognizer():
        """Load once, only if at least one video actually needs OCR."""
        nonlocal loaded
        if loaded is None:
            loaded = recognizer_provider() if recognizer_provider else create_recognizer(
                options.get("device", "cpu"), options.get("model_name", "PP-OCRv6_medium_rec"), options.get("model_dir")
            )
        return loaded

    exports = []
    errors = []
    output = Path(output_folder).resolve()
    for index, (video, destination) in enumerate(jobs, start=1):
        import sys
        print(f"[{index}/{len(jobs)}] {video.parent.name}/{video.name}", file=sys.stderr, flush=True)
        try:
            manifest = extract_video(video, destination, provenance=provenance,
                                     recognizer_provider=shared_recognizer, **options)
            exports.append({"source_video_file": video.name,
                            "output_bundle": destination.relative_to(output).as_posix(),
                            "frame_count": manifest["decoded_frame_count"],
                            "reused": manifest["reused"],
                            "release_id": provenance["release_id"]})
        except Exception as error:
            # Keep completed bundles while making failure impossible to miss.
            errors.append({"source_video_file": video.name,
                           "output_bundle": destination.relative_to(output).as_posix(),
                           "error": str(error)})
            print(f"  ERROR: {error}", file=sys.stderr, flush=True)
    summary = {"extractor_release": provenance, "exports": exports, "errors": errors}
    output.mkdir(parents=True, exist_ok=True)
    (output / "batch_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
