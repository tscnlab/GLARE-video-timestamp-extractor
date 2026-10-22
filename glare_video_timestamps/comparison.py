"""Compare benchmark bundles without hiding OCR or physical-event differences."""

import csv
import json
import math
from itertools import zip_longest
from pathlib import Path

from .provenance import sha256_file


def compare_csv(reference, candidate, confidence_fields):
    """Stream two CSVs and count semantic versus confidence-only differences.

    Missing/extra rows, changed headers and every non-confidence field count as
    semantic differences. Keep only five example frame IDs, not a full diff.
    """
    different = 0
    confidence_changed = 0
    maximum_delta = 0.0
    examples = []
    with reference.open(newline="", encoding="utf-8") as left, candidate.open(newline="", encoding="utf-8") as right:
        before, after = csv.DictReader(left), csv.DictReader(right)
        if before.fieldnames != after.fieldnames:
            return {"headers_match": False, "different_rows": None,
                    "confidence_changed_rows": None, "max_confidence_delta": None, "example_frames": []}
        confidence_fields = confidence_fields.intersection(before.fieldnames)
        for first, second in zip_longest(before, after):
            changed = first is None or second is None or any(
                first[key] != second[key] for key in before.fieldnames if key not in confidence_fields)
            if changed:
                different += 1
                if len(examples) < 5:
                    examples.append((first or second).get("frame_index"))
            if first is not None and second is not None:
                score_changed = any(first[key] != second[key] for key in confidence_fields)
                confidence_changed += score_changed
                for key in confidence_fields:
                    if first[key] != second[key]:
                        try:
                            delta = abs(float(first[key]) - float(second[key]))
                            if math.isfinite(delta):
                                maximum_delta = max(maximum_delta, delta)
                        except ValueError:
                            pass
    return {"headers_match": True, "different_rows": different,
            "confidence_changed_rows": confidence_changed,
            "max_confidence_delta": maximum_delta, "example_frames": examples}


def verified_manifest(folder):
    """Read a bundle only if all three scientific artifact hashes still match."""
    manifest = json.loads((folder / "manifest.json").read_text())
    hashes = manifest["output_hashes"]
    names = {"frame_timestamps.csv", "light_transitions.csv", "qc.json"}
    if set(hashes) != names or any(sha256_file(folder / name) != hashes[name] for name in names):
        raise ValueError(f"Corrupt/incomplete reference or candidate bundle: {folder.name}")
    return manifest


def compare_bundles(reference, candidate):
    """Return identical/confidence_only/different/incompatible for two bundles.

    Only thread count, MKL-DNN and batch size may vary. Input, frame window,
    source/dependencies, model hashes and all scientific settings must match.
    Confidence-only differences are exposed for review, not silently accepted.
    """
    reference, candidate = Path(reference), Path(candidate)
    before, after = verified_manifest(reference), verified_manifest(candidate)
    tuning = {"cpu_threads", "enable_mkldnn", "batch_size"}
    before_config = {key: value for key, value in before["extraction_config"].items() if key not in tuning}
    after_config = {key: value for key, value in after["extraction_config"].items() if key not in tuning}
    if (before_config != after_config or before["input_video_identity"] != after["input_video_identity"]
            or before["ocr_model"] != after["ocr_model"]):
        return {"status": "incompatible", "reason": "Input, window, software, model or scientific settings differ"}
    frames = compare_csv(reference / "frame_timestamps.csv", candidate / "frame_timestamps.csv",
                         {"confidence", "original_confidence"})
    events = compare_csv(reference / "light_transitions.csv", candidate / "light_transitions.csv", {"ocr_confidence"})
    before_qc = json.loads((reference / "qc.json").read_text())
    after_qc = json.loads((candidate / "qc.json").read_text())
    qc_fields = sorted(key for key in before_qc.keys() | after_qc.keys()
                       if key != "mean_accepted_confidence" and before_qc.get(key) != after_qc.get(key))
    semantic_match = (before["decoded_frame_count"] == after["decoded_frame_count"] and not qc_fields
                      and all(item["headers_match"] and item["different_rows"] == 0 for item in (frames, events)))
    exact = semantic_match and before["output_hashes"] == after["output_hashes"]
    return {"status": "identical" if exact else "confidence_only" if semantic_match else "different",
            "frame_timestamps": frames, "light_transitions": events, "qc_differing_fields": qc_fields}
