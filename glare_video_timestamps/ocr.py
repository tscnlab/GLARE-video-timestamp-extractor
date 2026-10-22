"""Same-frame red-clock OCR retries with explicit, retained first-pass evidence."""

import json
import math
import time

from .parsing import parse_timestamp


RETRY_METHODS = ("red_contrast", "red_binary")
RETRY_POLICY = {"version": 1, "methods": list(RETRY_METHODS), "required_agreement": 2,
                "red_excess_min": 20, "red_excess_fraction": 0.2, "padding_pixels": 8}
AUDIT_FIELDS = ["ocr_method", "original_confidence", "original_status", "ocr_retry_attempts"]


def observation(text, confidence, timestamp_format):
    """Return one parsed first-pass observation, retaining original OCR evidence."""
    normalized, _ = parse_timestamp(text, timestamp_format)
    return {"raw_text": text, "normalized_text": normalized, "selected_text": text,
            "confidence": confidence if math.isfinite(confidence) else "",
            "ocr_method": "original", "original_confidence": confidence if math.isfinite(confidence) else "",
            "original_status": "", "ocr_retry_attempts": "[]"}


def reading_status(text, confidence, timestamp_format, min_confidence):
    """Return the existing strict format/confidence status and parsed reading."""
    _, parsed = parse_timestamp(text, timestamp_format)
    status = ("invalid_format" if parsed is None else "low_confidence"
              if not math.isfinite(confidence) or confidence < min_confidence else "recognized")
    return status, parsed


def red_clock_image(image, method):
    """Return black red-clock glyphs on white, or None without red text evidence.

    Input is the same enlarged BGR crop used in the primary OCR pass. Red excess
    removes gray/illumination boundaries; both methods retain the entire red
    bounding box, including decimal suffixes, and add white padding. No text or
    timestamp is inferred, truncated, drawn or reconstructed.
    """
    import cv2
    import numpy as np

    blue, green, red = cv2.split(image.astype(np.float32))
    excess = np.maximum(0, red - np.maximum(green, blue))
    maximum = float(excess.max())
    if maximum < RETRY_POLICY["red_excess_min"]:
        return None
    mask = excess >= max(RETRY_POLICY["red_excess_min"], maximum * RETRY_POLICY["red_excess_fraction"])
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    signal = excess[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    gray = np.clip(255 * (1 - signal / maximum), 0, 255).astype(np.uint8)
    if method == "red_binary":
        _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method != "red_contrast":
        raise ValueError(f"Unknown red-clock retry method: {method}")
    pad = RETRY_POLICY["padding_pixels"]
    gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def retry_red_clocks(images, records, recognizer, *, batch_size, min_confidence,
                     timestamp_format, timings=None):
    """Retry failed observations on the same-frame red glyphs, requiring agreement.

    Mutate and return the supplied observation dictionaries. Original accepted
    readings are never retried/replaced. Two valid high-confidence retries must
    agree exactly in text meaning/kind/precision; otherwise keep the original
    failure. Every attempted result is retained as JSON in the observation.
    """
    failed = []
    attempts = {}
    for index, record in enumerate(records):
        score = float(record["confidence"]) if record["confidence"] != "" else float("nan")
        status, _ = reading_status(record["raw_text"], score, timestamp_format, min_confidence)
        record["status"] = record["original_status"] = status
        if status != "recognized":
            failed.append(index)
            attempts[index] = []
    if not failed:
        return records
    for method in RETRY_METHODS:
        preprocessing_started = time.perf_counter()
        prepared, indices = [], []
        for index in failed:
            image = red_clock_image(images[index], method)
            if image is None:
                attempts[index].append({"method": method, "status": "no_red_text"})
            else:
                prepared.append(image)
                indices.append(index)
        if timings is not None:
            timings.stages["ocr_retry_preprocessing"] += time.perf_counter() - preprocessing_started
        if not prepared:
            continue
        started = time.perf_counter()
        predictions = list(recognizer.predict(prepared, batch_size=batch_size))
        if timings is not None:
            timings.stages["ocr_retry_inference"] += time.perf_counter() - started
        if len(predictions) != len(indices):
            raise ValueError("Retry OCR returned a different number of results than input frames")
        for index, result in zip(indices, predictions):
            values = result.json["res"]
            text, score = str(values["rec_text"]), float(values["rec_score"])
            status, parsed = reading_status(text, score, timestamp_format, min_confidence)
            attempts[index].append({"method": method, "raw_text": text,
                                    "confidence": score if math.isfinite(score) else None,
                                    "status": status, "timestamp": parsed.timestamp if parsed else None})
    for index in failed:
        record = records[index]
        retries = attempts[index]
        record["ocr_retry_attempts"] = json.dumps(retries, sort_keys=True, allow_nan=False)
        if len(retries) == RETRY_POLICY["required_agreement"] and all(item["status"] == "recognized" for item in retries) \
                and retries[0]["timestamp"] == retries[1]["timestamp"]:
            record.update({"selected_text": retries[0]["raw_text"], "status": "recognized",
                           "confidence": min(item["confidence"] for item in retries),
                           "ocr_method": "red_text_consensus"})
    return records
