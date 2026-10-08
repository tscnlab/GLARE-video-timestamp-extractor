"""Stream frames through OCR and write auditable, precision-preserving bundles."""

import csv
import json
import math
import os
import shutil
import sys
import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

from . import __version__
from .parsing import parse_timestamp
from .provenance import get_provenance, require_release, runtime_metadata, sha256_file, utc_now


DEFAULT_ROI = (238, 2, 220, 36)
DEFAULT_MODEL = "PP-OCRv6_medium_rec"
SCHEMA_VERSION = "1.0.0"
CSV_FIELDS = ["frame_index", "timestamp", "timestamp_kind", "fraction_digits",
              "timestamp_precision_s", "clock_seconds", "confidence", "status",
              "sequence_warning", "raw_text", "normalized_text"]


def create_recognizer(device="cpu", model_name=DEFAULT_MODEL, model_dir=None):
    """Create the PaddleOCR recognizer lazily; CPU is the reproducible default."""
    from paddleocr import TextRecognition
    options = {"model_name": model_name, "device": device, "enable_mkldnn": False}
    if model_dir is not None:
        options["model_dir"] = str(model_dir)
    return TextRecognition(**options)


def model_identity(recognizer):
    """Record actual local OCR model artifact hashes when the backend exposes them."""
    predictor = getattr(recognizer, "paddlex_predictor", None)
    directory = getattr(predictor, "model_dir", None)
    if directory is None:
        return {"artifact_hashes": {}, "hash_status": "model_directory_unavailable"}
    directory = Path(directory)
    files = sorted(path for path in directory.glob("inference.*") if path.is_file())
    return {"artifact_hashes": {path.name: sha256_file(path) for path in files},
            "hash_status": "recorded" if files else "model_artifacts_unavailable"}


def video_metadata(video):
    """Read decoder metadata, explicitly naming the container's nominal time base."""
    import cv2
    fps = float(video.get(cv2.CAP_PROP_FPS))
    fps = fps if math.isfinite(fps) and fps > 0 else None
    count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    return {"nominal_fps": fps, "reported_frame_count": count if count > 0 else None,
            "frame_width": int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "frame_height": int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "nominal_duration_s": count / fps if fps and count > 0 else None,
            "timing_note": "Container FPS is never used to infer observed timestamps."}


def validate_options(roi, scale, batch_size, min_confidence, fraction_digits, max_frames, test_duration_seconds):
    """Validate explicit parameters before touching output or loading OCR weights."""
    if len(roi) != 4 or any(not isinstance(value, int) for value in roi):
        raise ValueError("roi must contain four integers: x y width height")
    x, y, width, height = roi
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError("ROI coordinates must be nonnegative and dimensions positive")
    if not math.isfinite(scale) or scale <= 0 or batch_size < 1:
        raise ValueError("Scale must be finite and positive, and batch_size >= 1")
    if not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be within [0, 1]")
    if fraction_digits != "auto" and fraction_digits not in range(7):
        raise ValueError("fraction_digits must be auto or an integer from 0 to 6")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")
    if test_duration_seconds is not None and (
        not math.isfinite(test_duration_seconds) or test_duration_seconds <= 0
    ):
        raise ValueError("test_duration_seconds must be finite and positive")
    if max_frames is not None and test_duration_seconds is not None:
        raise ValueError("Choose max_frames or test_duration_seconds, not both")


def decode_observations(video, path, recognizer, *, roi, scale, batch_size,
                        min_confidence, timestamp_format, frame_limit, progress,
                        progress_step, expected_frames):
    """Write one raw OCR observation per decoded frame using bounded batch memory.

    Returns decoded count and high-confidence format/precision counts. No frame
    sampling, interpolation or timestamp correction is performed.
    """
    import cv2
    x, y, width, height = roi
    images = []
    indices = []
    counts = Counter()
    decoded = 0
    recognized = 0
    last_progress = 0
    fields = ["frame_index", "raw_text", "normalized_text", "confidence", "status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        def recognize_batch():
            """Flush the current crop batch, preserving every failed reading."""
            nonlocal recognized, last_progress
            results = list(recognizer.predict(images, batch_size=batch_size))
            if len(results) != len(indices):
                raise ValueError("OCR returned a different number of results than input frames")
            for index, result in zip(indices, results):
                values = result.json["res"]
                text = str(values["rec_text"])
                confidence = float(values["rec_score"])
                normalized, parsed = parse_timestamp(text, timestamp_format)
                status = ("invalid_format" if parsed is None else
                          "low_confidence" if not math.isfinite(confidence) or confidence < min_confidence
                          else "recognized")
                if status == "recognized":
                    counts[(parsed.kind, parsed.fraction_digits)] += 1
                    recognized += 1
                writer.writerow({"frame_index": index, "raw_text": text,
                                 "normalized_text": normalized,
                                 "confidence": confidence if math.isfinite(confidence) else "",
                                 "status": status})
            if progress and (decoded - last_progress >= progress_step or decoded == expected_frames):
                denominator = expected_frames if expected_frames is not None else "?"
                print(f"  decoded {decoded}/{denominator} frames; valid OCR {recognized}",
                      file=sys.stderr, flush=True)
                last_progress = decoded
            images.clear()
            indices.clear()

        while frame_limit is None or decoded < frame_limit:
            read, frame = video.read()
            if not read:
                break
            crop = frame[y:y + height, x:x + width]
            if crop.shape[:2] != (height, width):
                raise ValueError(f"ROI {roi} exceeds decoded frame shape {frame.shape}")
            images.append(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
            indices.append(decoded)
            decoded += 1
            if len(images) == batch_size:
                recognize_batch()
        if images:
            recognize_batch()
    if decoded == 0:
        raise ValueError("No video frames were decoded")
    if expected_frames is not None and decoded < expected_frames:
        raise ValueError(f"Decoding stopped at frame {decoded}; expected {expected_frames}. No incomplete export was published.")
    return decoded, counts


def finalize_mapping(observations, output, counts, *, timestamp_format="auto", fraction_digits="auto"):
    """Retain measured precision and reject readings inconsistent with video format.

    Auto precision selects the most frequent valid high-confidence format and
    decimal-digit count. A missing suffix on a millisecond display becomes an
    explicit unexpected_precision gap, never a fabricated .000 value.
    Repeated seconds and natural midnight rollover are legitimate. Other
    backwards readings remain visible and are flagged, not repaired.
    """
    candidates = [(key, count) for key, count in counts.items()
                  if (fraction_digits == "auto" or key[1] == fraction_digits)
                  and (timestamp_format == "auto" or key[0] == timestamp_format)]
    selected = max(candidates, key=lambda item: (item[1], item[0]))[0] if candidates else None
    status_counts = Counter()
    confidence_sum = 0.0
    accepted = 0
    total = 0
    backwards = 0
    rollovers = 0
    repeats = 0
    previous = None
    first_timestamp = None
    last_timestamp = None
    with observations.open(newline="", encoding="utf-8") as source, output.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in csv.DictReader(source):
            total += 1
            status = row["status"]
            normalized, parsed = parse_timestamp(row["raw_text"], timestamp_format)
            if status == "recognized" and selected and (parsed.kind, parsed.fraction_digits) != selected:
                status = "unexpected_precision" if parsed.fraction_digits != selected[1] else "unexpected_format"
            if status == "recognized" and selected is None:
                status = "unexpected_precision"
            warning = ""
            reading = parsed if status == "recognized" else None
            if reading is not None:
                current = reading.ordering_seconds
                if previous is not None:
                    if current < previous:
                        if reading.kind == "clock" and previous > Decimal(18 * 3600) and current < Decimal(6 * 3600):
                            warning = "midnight_rollover"
                            rollovers += 1
                        else:
                            warning = "timestamp_moved_backwards"
                            backwards += 1
                    elif current == previous:
                        repeats += 1
                previous = current
                accepted += 1
                confidence_sum += float(row["confidence"])
                first_timestamp = first_timestamp or reading.timestamp
                last_timestamp = reading.timestamp
            status_counts[status] += 1
            writer.writerow({
                "frame_index": row["frame_index"],
                "timestamp": reading.timestamp if reading else "",
                "timestamp_kind": reading.kind if reading else "",
                "fraction_digits": reading.fraction_digits if reading else "",
                "timestamp_precision_s": reading.precision_s if reading else "",
                "clock_seconds": reading.clock_seconds if reading else "",
                "confidence": row["confidence"], "status": status,
                "sequence_warning": warning, "raw_text": row["raw_text"],
                "normalized_text": normalized,
            })
    coverage = accepted / total if total else 0
    return {
        "integrity_status": "pass", "quality_status": "pass" if coverage >= 0.9 and not backwards else "warning",
        "decoded_frame_count": total, "recognized_frame_count": accepted,
        "rejected_frame_count": total - accepted, "recognized_frame_fraction": coverage,
        "status_counts": dict(status_counts),
        "detected_timestamp_kind": selected[0] if selected else None,
        "detected_fraction_digits": selected[1] if selected else None,
        "observed_high_confidence_formats": {f"{kind}:{digits}": count for (kind, digits), count in sorted(counts.items())},
        "mean_accepted_confidence": confidence_sum / accepted if accepted else None,
        "first_timestamp": first_timestamp, "last_timestamp": last_timestamp,
        "backwards_timestamp_count": backwards, "midnight_rollover_count": rollovers,
        "repeated_timestamp_count": repeats,
        "precision_policy": "Observed decimal digits only; no interpolation, filling or smoothing",
    }


def matching_export(output, input_identity, config):
    """Return a complete matching export only after checking artifact hashes."""
    try:
        manifest = json.loads((output / "manifest.json").read_text())
        if not isinstance(manifest, dict):
            return None
        if manifest.get("export_schema_version") != SCHEMA_VERSION:
            return None
        if manifest.get("input_video_identity") != input_identity or manifest.get("extraction_config") != config:
            return None
        hashes = manifest.get("output_hashes", {})
        if set(hashes) != {"frame_timestamps.csv", "qc.json"}:
            return None
        if any(sha256_file(output / name) != value for name, value in hashes.items()):
            return None
        return manifest
    except (OSError, ValueError, TypeError):
        return None


def write_json(path, value):
    """Write a deterministic UTF-8 JSON artifact in the active staging folder."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def extract_video(input_video, output_folder, *, roi=DEFAULT_ROI, scale=3.0,
                  batch_size=32, min_confidence=0.9, timestamp_format="auto",
                  fraction_digits="auto", device="cpu", model_name=DEFAULT_MODEL,
                  model_dir=None, max_frames=None, test_duration_seconds=None,
                  overwrite=False, require_released_checkout=False, progress=True,
                  progress_step=300, recognizer_provider=None, provenance=None):
    """Export one row per decoded frame and return the provenance manifest.

    Full exports hash the raw video. Bounded tests identify it by filename,
    size and modification time, explicitly recording their partial scope.
    Existing complete matching bundles are reused before loading OCR. Conflicts
    require overwrite=True. Successful artifacts are staged before publication;
    failed decoding or OCR leaves previous exports untouched.
    """
    import cv2
    input_video = Path(input_video).resolve()
    output = Path(output_folder).resolve()
    if not input_video.is_file():
        raise FileNotFoundError(input_video)
    validate_options(roi, scale, batch_size, min_confidence, fraction_digits, max_frames, test_duration_seconds)
    if timestamp_format not in {"auto", "clock", "datetime"} or progress_step < 1:
        raise ValueError("Invalid timestamp format or progress_step")
    provenance = provenance if provenance is not None else get_provenance()
    if require_released_checkout:
        require_release(provenance)
    runtime = runtime_metadata()
    stat = input_video.stat()
    is_test = max_frames is not None or test_duration_seconds is not None
    identity = {"filename": input_video.name, "size_bytes": stat.st_size,
                "modified_time_ns": stat.st_mtime_ns,
                "sha256": None if is_test else sha256_file(input_video),
                "sha256_scope": "not_computed_for_bounded_test" if is_test else "full_file"}
    custom_model_hashes = None
    if model_dir is not None:
        directory = Path(model_dir)
        if not directory.is_dir():
            raise FileNotFoundError(f"OCR model directory not found: {directory}")
        custom_model_hashes = {path.name: sha256_file(path) for path in sorted(directory.glob("inference.*")) if path.is_file()}
    config = {"roi": list(roi), "scale": scale, "batch_size": batch_size,
              "min_confidence": min_confidence, "timestamp_format": timestamp_format,
              "fraction_digits": fraction_digits, "device": device, "model_name": model_name,
              "custom_model_hashes": custom_model_hashes,
              "max_frames": max_frames, "test_duration_seconds": test_duration_seconds,
              "extractor_release": provenance, "package_versions": runtime["packages"],
              "interpolation": False}
    existing = matching_export(output, identity, config)
    if existing and not overwrite:
        return {**existing, "reused": True}
    if not overwrite and any((output / name).exists() for name in ("frame_timestamps.csv", "qc.json", "manifest.json")):
        raise FileExistsError(f"Existing export is incomplete or differs: {output}. Use a new output folder or --overwrite.")
    video = cv2.VideoCapture(str(input_video))
    if not video.isOpened():
        video.release()
        raise ValueError(f"Cannot open video: {input_video.name}")
    staging = None
    try:
        metadata = video_metadata(video)
        x, y, width, height = roi
        if x + width > metadata["frame_width"] or y + height > metadata["frame_height"]:
            raise ValueError(f"ROI {roi} exceeds {metadata['frame_width']}x{metadata['frame_height']} video")
        limit = max_frames
        if test_duration_seconds is not None:
            if metadata["nominal_fps"] is None:
                raise ValueError("Cannot use test-duration-seconds without nominal FPS; use --max-frames")
            limit = math.ceil(test_duration_seconds * metadata["nominal_fps"])
        expected = metadata["reported_frame_count"]
        if limit is not None:
            expected = min(limit, expected) if expected is not None else limit
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".timestamp-staging-", dir=output.parent))
        recognizer = recognizer_provider() if recognizer_provider else create_recognizer(device, model_name, model_dir)
        weights = model_identity(recognizer)
        decoded, counts = decode_observations(
            video, staging / "observations.csv", recognizer, roi=roi, scale=scale,
            batch_size=batch_size, min_confidence=min_confidence,
            timestamp_format=timestamp_format, frame_limit=limit,
            progress=progress, progress_step=progress_step, expected_frames=expected,
        )
        qc = finalize_mapping(staging / "observations.csv", staging / "frame_timestamps.csv", counts,
                              timestamp_format=timestamp_format, fraction_digits=fraction_digits)
        qc["reported_frame_count_matches"] = (decoded == expected) if expected is not None else None
        write_json(staging / "qc.json", qc)
        # Detect a source being replaced or modified while it is processed.
        final_stat = input_video.stat()
        if (final_stat.st_size, final_stat.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise RuntimeError("Source video changed during extraction; no export was published")
        manifest = {
            "extractor": "glare-video-timestamp-extractor", "extractor_version": __version__,
            "export_schema_version": SCHEMA_VERSION, "extractor_release": provenance,
            "input_video_identity": identity, "source_video": metadata,
            "decoded_frame_count": decoded, "extraction_scope": "bounded_test" if is_test else "full_video",
            "extraction_config": config, "runtime": runtime, "ocr_model": weights,
            "output_hashes": {name: sha256_file(staging / name) for name in ("frame_timestamps.csv", "qc.json")},
            "generated_at": utc_now(), "timestamp_source": "burned_in_display_ocr",
            "timezone_policy": "Not inferred: clock-only readings have no date, and displayed datetimes have no timezone",
            "precision_policy": "Preserve observed precision; no interpolation or filling",
            "reused": False,
        }
        write_json(staging / "manifest.json", manifest)
        output.mkdir(parents=True, exist_ok=True)
        # Publish manifest last. A concurrent reader cannot accept a new mixed
        # bundle while its CSV/QC hashes still differ from the old manifest.
        for name in ("frame_timestamps.csv", "qc.json", "manifest.json"):
            os.replace(staging / name, output / name)
        return manifest
    finally:
        video.release()
        if staging is not None:
            shutil.rmtree(staging)
