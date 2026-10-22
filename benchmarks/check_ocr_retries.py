"""Test real same-frame red-clock retries on archived failed OCR observations."""

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path


def collect_crops(data_root, exports_root, output):
    """Save lossless same-frame crops and archived first-pass observations.

    Source video sizes and decoder positions are checked; archived full-video
    hashes are retained as provenance but are not rehashed in this bounded
    diagnostic. No primary export or source video is modified.
    """
    import cv2
    from glare_video_timestamps.provenance import sha256_file

    crop_folder = output / "crops"
    crop_folder.mkdir()
    collected = []
    for bundle in sorted(exports_root.iterdir()):
        if not (bundle / "manifest.json").is_file():
            continue
        manifest = json.loads((bundle / "manifest.json").read_text())
        config = manifest["extraction_config"]
        with (bundle / "frame_timestamps.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        with (bundle / "light_transitions.csv").open(newline="") as handle:
            events = {int(row["frame_index"]): row["transition"] for row in csv.DictReader(handle)}
        failures = [i for i, row in enumerate(rows) if row["status"] != "recognized"]
        if not failures:
            continue
        identity = manifest["input_video_identity"]
        video = data_root / bundle.relative_to(exports_root) / identity["filename"]
        if video.stat().st_size != identity["size_bytes"]:
            raise ValueError(f"Source size differs from archived input: {bundle.name}")
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise ValueError(f"Cannot open source for {bundle.name}")
        try:
            for i in failures:
                row = rows[i]
                index = int(row["frame_index"])
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok or int(round(capture.get(cv2.CAP_PROP_POS_FRAMES))) != index + 1:
                    raise ValueError(f"Cannot decode exact frame {bundle.name}/{index}")
                x, y, width, height = config["roi"]
                crop = cv2.resize(frame[y:y + height, x:x + width], None,
                                  fx=config["scale"], fy=config["scale"], interpolation=cv2.INTER_CUBIC)
                image_path = crop_folder / f"{bundle.name}-{index}.png"
                if not cv2.imwrite(str(image_path), crop):
                    raise OSError(f"Cannot save {image_path}")
                left, right = i - 1, i + 1
                while left >= 0 and rows[left]["status"] != "recognized":
                    left -= 1
                while right < len(rows) and rows[right]["status"] != "recognized":
                    right += 1
                collected.append({"participant": bundle.name, "frame_index": index,
                                  "image": image_path.relative_to(output).as_posix(),
                                  "image_sha256": sha256_file(image_path), "source_identity": identity,
                                  "original": row, "event": events.get(index),
                                  "previous": rows[left]["timestamp"] if left >= 0 else None,
                                  "next": rows[right]["timestamp"] if right < len(rows) else None})
        finally:
            capture.release()
        print(f"{bundle.name}: collected {len(failures)} failed-frame crops", flush=True)
    return collected


def main():
    """Collect known failures or reuse verified crops, then save a separate audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--exports-root", type=Path, default=Path("exports/full-cohort"))
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--reuse-crops", type=Path, help="Prior diagnostic folder with crops and frames.json.")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-confidence", type=float, default=0.9)
    args = parser.parse_args()
    if args.cpu_threads < 1 or args.batch_size < 1 or not 0 <= args.min_confidence <= 1:
        parser.error("Use positive threads/batch size and confidence within [0, 1]")
    if not args.reuse_crops and args.data_root is None:
        parser.error("Supply --data-root or --reuse-crops")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(args.cpu_threads)
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cv2
    from glare_video_timestamps.extraction import create_recognizer, model_identity, write_json
    from glare_video_timestamps.ocr import RETRY_POLICY, observation, retry_red_clocks
    from glare_video_timestamps.parsing import parse_timestamp
    from glare_video_timestamps.provenance import get_provenance, runtime_metadata, sha256_file

    args.output_folder.mkdir(parents=True, exist_ok=False)
    if args.reuse_crops:
        frames = json.loads((args.reuse_crops / "frames.json").read_text())
        crop_root = args.reuse_crops
    else:
        frames = collect_crops(args.data_root, args.exports_root, args.output_folder)
        crop_root = args.output_folder
    write_json(args.output_folder / "frames.json", frames)
    images = []
    for frame in frames:
        path = crop_root / frame["image"]
        if sha256_file(path) != frame["image_sha256"]:
            raise ValueError(f"Changed crop: {path}")
        images.append(cv2.imread(str(path)))
        if crop_root != args.output_folder:
            destination = args.output_folder / frame["image"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
    records = [observation(frame["original"]["raw_text"], float(frame["original"]["confidence"]), "clock")
               for frame in frames]
    recognizer = create_recognizer(model_dir=args.model_dir, cpu_threads=args.cpu_threads)
    try:
        started = time.perf_counter()
        retry_red_clocks(images, records, recognizer, batch_size=args.batch_size,
                         min_confidence=args.min_confidence, timestamp_format="clock")
        elapsed = time.perf_counter() - started
        results = [{**frame, "retry": record} for frame, record in zip(frames, records)]
        for row in results:
            _, selected = parse_timestamp(row["retry"]["selected_text"], "clock")
            _, previous = parse_timestamp(row["previous"] or "", "clock")
            _, following = parse_timestamp(row["next"] or "", "clock")
            # Neighbours are a post-hoc QC check, never an inference input.
            row["within_neighbour_bounds"] = (
                previous.ordering_seconds <= selected.ordering_seconds <= following.ordering_seconds
                if selected and previous and following and previous.ordering_seconds <= following.ordering_seconds
                else None)
        summary = {"tested_frames": len(records), "recovered": sum(row["ocr_method"] != "original" for row in records),
                   "event_frames": sum(bool(frame["event"]) for frame in frames),
                   "recovered_event_frames": sum(bool(frame["event"]) and row["ocr_method"] != "original"
                                                 for frame, row in zip(frames, records)),
                   "retry_wall_seconds": elapsed, "retry_policy": RETRY_POLICY,
                   "min_confidence": args.min_confidence, "batch_size": args.batch_size,
                   "cpu_threads": args.cpu_threads, "runtime": runtime_metadata(),
                   "model": model_identity(recognizer), "source": get_provenance(), "results": results}
        summary["neighbour_bound_disagreements"] = sum(row["within_neighbour_bounds"] is False for row in results)
        write_json(args.output_folder / "retry_summary.json", summary)
        save_review_pages(args.output_folder, images, results)
        print(json.dumps({key: value for key, value in summary.items() if key not in {"results", "source", "runtime", "model"}}, indent=2))
    finally:
        recognizer.close()


def save_review_pages(output, images, results):
    """Save labelled unmodified source-crop contact sheets for visual review."""
    import cv2
    import numpy as np

    if not images:
        return
    width = max(image.shape[1] for image in images)
    height = max(image.shape[0] for image in images) + 32
    for start in range(0, len(images), 15):
        canvas = np.full((5 * height, 3 * width, 3), 245, np.uint8)
        for index, (image, row) in enumerate(zip(images[start:start + 15], results[start:start + 15])):
            x, y = (index % 3) * width, (index // 3) * height
            label = f"{row['participant']} / {row['frame_index']} : {row['retry']['selected_text']}"
            cv2.putText(canvas, label, (x + 8, y + 22), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (0, 0, 0), 1, cv2.LINE_AA)
            canvas[y + 32:y + 32 + image.shape[0], x:x + image.shape[1]] = image
        if not cv2.imwrite(str(output / f"review-{start // 15 + 1}.png"), canvas):
            raise OSError("Cannot save OCR review contact sheet")


if __name__ == "__main__":
    main()
