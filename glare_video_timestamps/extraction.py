"""Stream frames through OCR and write auditable, precision-preserving bundles."""

import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

from . import __version__
from .parsing import parse_timestamp
from .ocr import AUDIT_FIELDS, RETRY_POLICY, observation, retry_red_clocks
from .performance import PerformanceRecorder, recognizer_metadata
from .light import DEFAULT_LAMP_ROI, EVENT_FIELDS, MEASUREMENT_FIELDS, LightConfig, detect_light_transitions, measure_lamp
from .provenance import get_provenance, require_release, runtime_metadata, sha256_file, utc_now


DEFAULT_ROI = (238, 2, 220, 36)
DEFAULT_MODEL = "PP-OCRv6_medium_rec"
DEFAULT_CPU_THREADS = 10
SCHEMA_VERSION = "1.2.0"
CSV_FIELDS = ["frame_index", "timestamp", "timestamp_kind", "fraction_digits",
              "timestamp_precision_s", "clock_seconds", "confidence", "status",
              "sequence_warning", "raw_text", "normalized_text", *AUDIT_FIELDS]


def validate_cpu_options(cpu_threads, enable_mkldnn):
    """Reject invalid inference settings before model loading or output writes."""
    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1:
        raise ValueError("cpu_threads must be a positive integer")
    if not isinstance(enable_mkldnn, bool):
        raise ValueError("enable_mkldnn must be a boolean")


def create_recognizer(device="cpu", model_name=DEFAULT_MODEL, model_dir=None, *,
                      cpu_threads=DEFAULT_CPU_THREADS, enable_mkldnn=False):
    """Create the recognizer with explicit CPU settings, preserving prior defaults.

    cpu_threads configures native CPU inference, not Python workers. Requested
    MKL-DNN acceleration may be unavailable for a platform/model/backend.
    """
    validate_cpu_options(cpu_threads, enable_mkldnn)
    from paddleocr import TextRecognition
    options = {"model_name": model_name, "device": device,
               "cpu_threads": cpu_threads, "enable_mkldnn": enable_mkldnn}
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
    """Read decoder frame-count and image-dimension metadata."""
    import cv2
    count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    return {"reported_frame_count": count if count > 0 else None,
            "frame_width": int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "frame_height": int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))}


def validate_options(roi, scale, batch_size, min_confidence, fraction_digits,
                     test_start_frame, test_duration_frames):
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
    if not isinstance(test_start_frame, int) or test_start_frame < 0:
        raise ValueError("test_start_frame must be a nonnegative integer")
    if (test_duration_frames is not None and
            (not isinstance(test_duration_frames, int) or test_duration_frames < 1)):
        raise ValueError("test_duration_frames must be a positive integer")


def decode_observations(video, path, recognizer, *, roi, scale, batch_size,
                        min_confidence, timestamp_format, frame_limit, progress,
                        progress_step, expected_frames, start_frame=0, lamp_roi=None,
                        timings=None):
    """Write one raw OCR observation per decoded frame using bounded batch memory.

    Returns decoded count and high-confidence format/precision counts. No frame
    sampling, interpolation or timestamp imputation is performed. Failed red
    clocks get audited same-frame retries before the batch crops are discarded.
    An optional
    PerformanceRecorder collects decoding, preprocessing and OCR/CSV timings.
    """
    import cv2
    timings = timings if timings is not None else PerformanceRecorder()
    x, y, width, height = roi
    images = []
    indices = []
    lamp_rows = []
    counts = Counter()
    decoded = 0
    recognized = 0
    last_progress = 0
    started = time.perf_counter()
    fields = ["frame_index", "raw_text", "normalized_text", "selected_text", "confidence", "status",
              *AUDIT_FIELDS, *MEASUREMENT_FIELDS]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        def recognize_batch():
            """Flush the current crop batch, preserving every failed reading."""
            nonlocal recognized, last_progress
            prediction_started = time.perf_counter()
            # predict() can be lazy: time consumption, not just generator creation.
            results = list(recognizer.predict(images, batch_size=batch_size))
            timings.prediction(len(images), time.perf_counter() - prediction_started)
            if len(results) != len(indices):
                raise ValueError("OCR returned a different number of results than input frames")
            with timings.measure("observation_parsing_and_writing"):
                records = [observation(str(result.json["res"]["rec_text"]),
                                       float(result.json["res"]["rec_score"]), timestamp_format)
                           for result in results]
            retry_red_clocks(images, records, recognizer, batch_size=batch_size,
                             min_confidence=min_confidence, timestamp_format=timestamp_format,
                             timings=timings)
            with timings.measure("observation_parsing_and_writing"):
                for index, record, lamp in zip(indices, records, lamp_rows):
                    _, parsed = parse_timestamp(record["selected_text"], timestamp_format)
                    if record["status"] == "recognized":
                        counts[(parsed.kind, parsed.fraction_digits)] += 1
                        recognized += 1
                    writer.writerow({"frame_index": index, **record, **lamp})
            if progress and (decoded - last_progress >= progress_step or decoded == expected_frames):
                denominator = expected_frames if expected_frames is not None else "?"
                elapsed = time.perf_counter() - started
                rate = decoded / elapsed if elapsed > 0 else 0
                remaining = max(0, expected_frames - decoded) / rate if expected_frames and rate else None
                eta = f"; ETA {remaining / 3600:.2f} h" if remaining is not None else ""
                print(f"  decoded {decoded}/{denominator} frames; valid OCR {recognized}; {rate:.1f} frames/s{eta}",
                      file=sys.stderr, flush=True)
                last_progress = decoded
            images.clear()
            indices.clear()
            lamp_rows.clear()

        while frame_limit is None or decoded < frame_limit:
            with timings.measure("video_decoding"):
                read, frame = video.read()
            if not read:
                break
            with timings.measure("preprocessing_and_lamp_measurement"):
                crop = frame[y:y + height, x:x + width]
                if crop.shape[:2] != (height, width):
                    raise ValueError(f"ROI {roi} exceeds decoded frame shape {frame.shape}")
                images.append(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
                indices.append(start_frame + decoded)
                lamp_rows.append(measure_lamp(frame, lamp_roi) if lamp_roi is not None else {})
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


def add_light_annotations(mapping, observations, output, transitions_output,
                          lamp_config=None, frame_offset=0, timings=None):
    """Attach physical frame events and their exact observed OCR readings.

    This pass reads already collected lamp measurements and timestamps only;
    it neither decodes videos again nor runs additional OCR. Event timestamps
    remain missing when OCR at the event frame failed. Raw RGB/gray measurements
    are retained so detections can be inspected/recomputed independently. An
    optional PerformanceRecorder separates measurement loading/detection/I/O.
    """
    import numpy as np
    timings = timings if timings is not None else PerformanceRecorder()
    values = None
    states = None
    events = []
    light_qc = {"enabled": False}
    if lamp_config is not None:
        with timings.measure("lamp_measurement_loading"):
            with observations.open(newline="", encoding="utf-8") as source:
                values = np.asarray([[float(row[name]) for name in MEASUREMENT_FIELDS]
                                     for row in csv.DictReader(source)])
        with timings.measure("lamp_detection"):
            states, relative_events, light_qc = detect_light_transitions(values, lamp_config)
        events = [
            {
                **event,
                "frame_index": event["frame_index"] + frame_offset,
                "previous_frame_index": event["previous_frame_index"] + frame_offset,
            }
            for event in relative_events
        ]
    csv_started = time.perf_counter()
    by_frame = {row["frame_index"]: row for row in events}
    enriched_events = []
    output_fields = [*CSV_FIELDS, *MEASUREMENT_FIELDS, "light_state", "lights_on", "lights_off", "light_cycle_id"]
    active_cycle = ""
    with mapping.open(newline="", encoding="utf-8") as source, output.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=output_fields)
        writer.writeheader()
        for row in csv.DictReader(source):
            row = {key: row[key] for key in CSV_FIELDS}
            frame = int(row["frame_index"])
            relative_frame = frame - frame_offset
            event = by_frame.get(frame)
            if event is not None:
                active_cycle = event["cycle_id"]
                enriched = {**event, **{key: row[key] for key in (
                    "timestamp", "timestamp_kind", "fraction_digits", "timestamp_precision_s", "clock_seconds")},
                    "ocr_confidence": row["confidence"], "timestamp_status": row["status"]}
                if not row["timestamp"]:
                    enriched["quality_status"] += "_no_timestamp"
                enriched_events.append(enriched)
            row.update({name: float(values[relative_frame, index]) if values is not None else ""
                        for index, name in enumerate(MEASUREMENT_FIELDS)})
            row.update({"light_state": str(states[relative_frame]) if states is not None else "DISABLED",
                        "lights_on": int(event is not None and event["transition"] == "lights_on") if states is not None else "",
                        "lights_off": int(event is not None and event["transition"] == "lights_off") if states is not None else "",
                        "light_cycle_id": active_cycle if states is not None else ""})
            writer.writerow(row)
            if event is not None and event["transition"] == "lights_off":
                active_cycle = ""
    with transitions_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVENT_FIELDS)
        writer.writeheader()
        writer.writerows(enriched_events)
    light_qc["transition_timestamp_missing_count"] = sum(not row["timestamp"] for row in enriched_events)
    timings.stages["final_csv_writing"] += time.perf_counter() - csv_started
    return light_qc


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
    original_counts = Counter()
    retry_frames = retry_agreements = retry_recovered = 0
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
            original_counts[row.get("original_status", status)] += 1
            consensus = row.get("ocr_method") == "red_text_consensus"
            retry_frames += row.get("ocr_retry_attempts", "[]") != "[]"
            retry_agreements += consensus
            normalized, _ = parse_timestamp(row["raw_text"], timestamp_format)
            _, parsed = parse_timestamp(row.get("selected_text", row["raw_text"]), timestamp_format)
            if status == "recognized" and selected and (parsed.kind, parsed.fraction_digits) != selected:
                status = "unexpected_precision" if parsed.fraction_digits != selected[1] else "unexpected_format"
            if status == "recognized" and selected is None:
                status = "unexpected_precision"
            warning = ""
            reading = parsed if status == "recognized" else None
            if reading is not None:
                retry_recovered += consensus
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
                **{key: row.get(key, "") for key in AUDIT_FIELDS},
            })
    coverage = accepted / total if total else 0
    return {
        "integrity_status": "pass", "quality_status": "pass" if coverage >= 0.9 and not backwards else "warning",
        "decoded_frame_count": total, "recognized_frame_count": accepted,
        "rejected_frame_count": total - accepted, "recognized_frame_fraction": coverage,
        "status_counts": dict(status_counts),
        "first_pass_status_counts": dict(original_counts),
        "ocr_retry_frame_count": retry_frames, "ocr_retry_consensus_frame_count": retry_agreements,
        "ocr_retry_recovered_frame_count": retry_recovered,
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
        if set(hashes) != {"frame_timestamps.csv", "light_transitions.csv", "qc.json"}:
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
                  model_dir=None, test_start_frame=0, test_duration_frames=None,
                  overwrite=False, require_released_checkout=False, progress=True,
                  progress_step=300, recognizer_provider=None, provenance=None,
                  lamp_roi=DEFAULT_LAMP_ROI, lamp_config=LightConfig(),
                  cpu_threads=DEFAULT_CPU_THREADS, enable_mkldnn=False):
    """Export one row per decoded frame and return the provenance manifest.

    Full exports hash the raw video. Bounded tests identify it by filename,
    size and modification time, explicitly recording their partial scope.
    Existing complete matching bundles are reused before loading OCR. Conflicts
    require overwrite=True. Successful artifacts are staged before publication;
    failed decoding or OCR leaves previous exports untouched. Performance
    diagnostics in the manifest measure processing, not recording duration;
    the batch runner additionally times publication and decoder cleanup.
    """
    timings = PerformanceRecorder()
    import cv2
    input_video = Path(input_video).resolve()
    output = Path(output_folder).resolve()
    if not input_video.is_file():
        raise FileNotFoundError(input_video)
    validate_options(roi, scale, batch_size, min_confidence, fraction_digits,
                     test_start_frame, test_duration_frames)
    validate_cpu_options(cpu_threads, enable_mkldnn)
    if lamp_roi is not None:
        validate_options(lamp_roi, scale, batch_size, min_confidence,
                         fraction_digits, test_start_frame,
                         test_duration_frames)
        lamp_config.validate()
    if timestamp_format not in {"auto", "clock", "datetime"} or progress_step < 1:
        raise ValueError("Invalid timestamp format or progress_step")
    provenance = provenance if provenance is not None else get_provenance()
    if require_released_checkout:
        require_release(provenance)
    runtime = runtime_metadata()
    stat = input_video.stat()
    is_test = test_start_frame != 0 or test_duration_frames is not None
    input_hash = None
    if not is_test:
        with timings.measure("input_hashing"):
            input_hash = sha256_file(input_video)
    identity = {"filename": input_video.name, "size_bytes": stat.st_size,
                "modified_time_ns": stat.st_mtime_ns,
                "sha256": input_hash,
                "sha256_scope": "not_computed_for_bounded_test" if is_test else "full_file"}
    custom_model_hashes = None
    if model_dir is not None:
        directory = Path(model_dir)
        if not directory.is_dir():
            raise FileNotFoundError(f"OCR model directory not found: {directory}")
        with timings.measure("custom_model_hashing"):
            custom_model_hashes = {path.name: sha256_file(path) for path in sorted(directory.glob("inference.*")) if path.is_file()}
    config = {"roi": list(roi), "scale": scale, "batch_size": batch_size,
              "cpu_threads": cpu_threads, "enable_mkldnn": enable_mkldnn,
              "min_confidence": min_confidence, "timestamp_format": timestamp_format,
              "fraction_digits": fraction_digits, "device": device, "model_name": model_name,
              "custom_model_hashes": custom_model_hashes,
              "ocr_retry": RETRY_POLICY,
              "test_start_frame": test_start_frame,
              "test_duration_frames": test_duration_frames,
              "extractor_release": provenance, "package_versions": runtime["packages"],
              "light_detection": {"enabled": lamp_roi is not None,
                                  "roi": list(lamp_roi) if lamp_roi is not None else None,
                                  "parameters": lamp_config.to_dict() if lamp_roi is not None else None},
              "interpolation": False}
    with timings.measure("export_reuse_check"):
        existing = matching_export(output, identity, config)
    if existing and not overwrite:
        return {**existing, "reused": True}
    if not overwrite and any((output / name).exists() for name in ("frame_timestamps.csv", "light_transitions.csv", "qc.json", "manifest.json")):
        raise FileExistsError(f"Existing export is incomplete or differs: {output}. Use a new output folder or --overwrite.")
    decoder_started = time.perf_counter()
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
        if lamp_roi is not None:
            lamp_x, lamp_y, lamp_width, lamp_height = lamp_roi
            if lamp_x + lamp_width > metadata["frame_width"] or lamp_y + lamp_height > metadata["frame_height"]:
                raise ValueError(f"Lamp ROI {lamp_roi} exceeds video dimensions. Configure --lamp-roi or --no-light-detection.")
        limit = test_duration_frames
        reported_count = metadata["reported_frame_count"]
        if reported_count is not None and test_start_frame >= reported_count:
            raise ValueError(
                f"test_start_frame {test_start_frame} is outside the "
                f"{reported_count}-frame video"
            )
        if test_start_frame:
            positioned = video.set(cv2.CAP_PROP_POS_FRAMES, test_start_frame)
            actual_position = int(round(video.get(cv2.CAP_PROP_POS_FRAMES)))
            if not positioned or actual_position != test_start_frame:
                raise ValueError(
                    f"Could not seek to source frame {test_start_frame}; "
                    f"decoder reported frame {actual_position}"
                )
        expected = (
            reported_count - test_start_frame
            if reported_count is not None
            else None
        )
        if limit is not None:
            expected = min(limit, expected) if expected is not None else limit
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".timestamp-staging-", dir=output.parent))
        timings.stages["decoder_setup_and_seek"] += time.perf_counter() - decoder_started
        with timings.measure("model_acquisition"):
            recognizer = recognizer_provider() if recognizer_provider else create_recognizer(
                device, model_name, model_dir, cpu_threads=cpu_threads, enable_mkldnn=enable_mkldnn)
        runtime["ocr_backend_options"] = recognizer_metadata(recognizer)
        with timings.measure("model_artifact_hashing"):
            weights = model_identity(recognizer)
        decoded, counts = decode_observations(
            video, staging / "observations.csv", recognizer, roi=roi, scale=scale,
            batch_size=batch_size, min_confidence=min_confidence,
            timestamp_format=timestamp_format, frame_limit=limit,
            progress=progress, progress_step=progress_step, expected_frames=expected,
            start_frame=test_start_frame, lamp_roi=lamp_roi, timings=timings,
        )
        with timings.measure("timestamp_validation"):
            qc = finalize_mapping(staging / "observations.csv", staging / "timestamp_mapping.csv", counts,
                                  timestamp_format=timestamp_format, fraction_digits=fraction_digits)
        qc["light_detection"] = add_light_annotations(
            staging / "timestamp_mapping.csv", staging / "observations.csv",
            staging / "frame_timestamps.csv", staging / "light_transitions.csv",
            lamp_config if lamp_roi is not None else None,
            frame_offset=test_start_frame, timings=timings,
        )
        qc["reported_frame_count_matches"] = (decoded == expected) if expected is not None else None
        with timings.measure("qc_writing"):
            write_json(staging / "qc.json", qc)
        # Detect a source being replaced or modified while it is processed.
        final_stat = input_video.stat()
        if (final_stat.st_size, final_stat.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise RuntimeError("Source video changed during extraction; no export was published")
        with timings.measure("output_hashing"):
            output_hashes = {name: sha256_file(staging / name)
                             for name in ("frame_timestamps.csv", "light_transitions.csv", "qc.json")}
        manifest = {
            "extractor": "glare-video-timestamp-extractor", "extractor_version": __version__,
            "export_schema_version": SCHEMA_VERSION, "extractor_release": provenance,
            "input_video_identity": identity, "source_video": metadata,
            "decoded_frame_count": decoded, "extraction_scope": "bounded_test" if is_test else "full_video",
            "extraction_config": config, "runtime": runtime, "ocr_model": weights,
            "output_hashes": output_hashes,
            "generated_at": utc_now(), "timestamp_source": "burned_in_display_ocr",
            "timezone_policy": "Not inferred: clock-only readings have no date, and displayed datetimes have no timezone",
            "precision_policy": "Preserve observed precision; no interpolation or filling",
            "reused": False,
        }
        manifest["performance"] = timings.snapshot(decoded)
        write_json(staging / "manifest.json", manifest)
        output.mkdir(parents=True, exist_ok=True)
        # Publish manifest last. A concurrent reader cannot accept a new mixed
        # bundle while its CSV/QC hashes still differ from the old manifest.
        for name in ("frame_timestamps.csv", "light_transitions.csv", "qc.json", "manifest.json"):
            os.replace(staging / name, output / name)
        return manifest
    finally:
        video.release()
        if staging is not None:
            shutil.rmtree(staging)
