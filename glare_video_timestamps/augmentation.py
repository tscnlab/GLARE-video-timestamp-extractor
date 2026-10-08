"""Add source transitions to existing timestamp exports without repeating OCR."""

import csv
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from . import __version__
from .light import MEASUREMENT_FIELDS, measure_lamp
from .provenance import runtime_metadata, sha256_file, utc_now


def augment_light_events(input_video, output, *, lamp_roi, lamp_config,
                         provenance, progress=True, progress_step=300, overwrite=False):
    """Re-decode pixels only, preserving exact original frame timestamps/provenance.

    This explicit augmentation mode replaces a verified bundle after successful
    staging. Its timestamp origin records the original extractor/configuration,
    model identity and CSV hash. Invalid/tampered mappings or changed raw videos
    are refused. No recognition model is loaded and no timestamp is inferred.
    """
    import cv2
    from .extraction import CSV_FIELDS, SCHEMA_VERSION, add_light_annotations, matching_export, video_metadata, write_json
    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Light-events-only requires a completed timestamp export at the same output location")
    original = json.loads(manifest_path.read_text())
    if original.get("extractor") != "glare-video-timestamp-extractor" or original.get("export_schema_version") not in {"1.0.0", SCHEMA_VERSION}:
        raise ValueError("Unsupported timestamp bundle for augmentation")
    for name, expected in original["output_hashes"].items():
        if name not in {"frame_timestamps.csv", "qc.json", "light_transitions.csv"}:
            raise ValueError("Unexpected artifact in timestamp manifest")
        if sha256_file(output / name) != expected:
            raise ValueError(f"Timestamp bundle has been altered: {name}")
    identity = original["input_video_identity"]
    stat = input_video.stat()
    if (identity["filename"], identity["size_bytes"], identity["modified_time_ns"]) != (input_video.name, stat.st_size, stat.st_mtime_ns):
        raise ValueError("The raw video does not match the timestamp bundle")
    if identity["sha256"] is not None and sha256_file(input_video) != identity["sha256"]:
        raise ValueError("The raw video's SHA-256 differs from the timestamp bundle")
    timestamp_origin = original.get("timestamp_origin", {
        "extractor_release": original["extractor_release"],
        "extraction_config": original["extraction_config"],
        "runtime": original["runtime"], "ocr_model": original["ocr_model"],
        "original_csv_sha256": original["output_hashes"]["frame_timestamps.csv"],
    })
    runtime = runtime_metadata()
    config = {"light_events_only": True, "timestamp_origin": timestamp_origin,
              "light_detection": {"enabled": True, "roi": list(lamp_roi), "parameters": lamp_config.to_dict()},
              "extractor_release": provenance, "package_versions": runtime["packages"], "interpolation": False}
    existing = matching_export(output, identity, config)
    if existing and not overwrite:
        return {**existing, "reused": True}
    frame_count = int(original["decoded_frame_count"])
    with (output / "frame_timestamps.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not set(CSV_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Timestamp CSV is missing required fields")
        actual_count = 0
        for row in reader:
            if int(row["frame_index"]) != actual_count:
                raise ValueError("Timestamp frame indices must start at zero and be consecutive")
            actual_count += 1
        if actual_count != frame_count:
            raise ValueError("Timestamp CSV frame count differs from its manifest")
    video = cv2.VideoCapture(str(input_video))
    if not video.isOpened():
        video.release()
        raise ValueError("Could not open the raw video for lamp measurements")
    staging = Path(tempfile.mkdtemp(prefix=".light-staging-", dir=output.parent))
    try:
        metadata = video_metadata(video)
        x, y, width, height = lamp_roi
        if x + width > metadata["frame_width"] or y + height > metadata["frame_height"]:
            raise ValueError("Lamp ROI exceeds video dimensions")
        started = time.perf_counter()
        with (staging / "observations.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MEASUREMENT_FIELDS)
            writer.writeheader()
            for frame in range(frame_count):
                ok, image = video.read()
                if not ok:
                    raise ValueError(f"Video decoding failed at frame {frame}; no augmented export was published")
                writer.writerow(measure_lamp(image, lamp_roi))
                if progress and ((frame + 1) % progress_step == 0 or frame + 1 == frame_count):
                    import sys
                    rate = (frame + 1) / max(time.perf_counter() - started, .001)
                    print(f"  lamp-only {frame+1}/{frame_count} frames; {rate:.1f} frames/s", file=sys.stderr, flush=True)
        qc = json.loads((output / "qc.json").read_text())
        qc["light_detection"] = add_light_annotations(
            output / "frame_timestamps.csv", staging / "observations.csv",
            staging / "frame_timestamps.csv", staging / "light_transitions.csv", lamp_config,
        )
        write_json(staging / "qc.json", qc)
        final_stat = input_video.stat()
        if (stat.st_size, stat.st_mtime_ns) != (final_stat.st_size, final_stat.st_mtime_ns):
            raise RuntimeError("Raw video changed during augmentation")
        manifest = {**original, "extractor_version": __version__, "export_schema_version": SCHEMA_VERSION,
                    "extractor_release": provenance, "timestamp_origin": timestamp_origin,
                    "extraction_config": config, "runtime": runtime, "generated_at": utc_now(),
                    "output_hashes": {name: sha256_file(staging / name) for name in (
                        "frame_timestamps.csv", "light_transitions.csv", "qc.json")}, "reused": False}
        write_json(staging / "manifest.json", manifest)
        for name in ("frame_timestamps.csv", "light_transitions.csv", "qc.json", "manifest.json"):
            os.replace(staging / name, output / name)
        return manifest
    finally:
        video.release()
        shutil.rmtree(staging)
