"""Check conservative red-clock retries, audit evidence and precision handling."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from glare_video_timestamps.extraction import extract_video
from glare_video_timestamps.ocr import observation, red_clock_image, retry_red_clocks
from test_extraction import Result


class RetryRecognizer:
    """Return a separate deterministic result list per prediction invocation."""

    def __init__(self, calls):
        """Store planned primary/retry results without loading a model."""
        self.calls = list(calls)

    def predict(self, images, batch_size):
        """Consume exactly one planned result list, leaving assertions to tests."""
        return self.calls.pop(0)


def red_image():
    """Return a real red clock crop with a fractional suffix for preprocessing."""
    image = np.full((60, 300, 3), 70, np.uint8)
    cv2.putText(image, "10:33:28.698", (3, 40), cv2.FONT_HERSHEY_SIMPLEX,
                .8, (0, 0, 255), 2, cv2.LINE_AA)
    return image


class RetryTests(unittest.TestCase):
    """Never fill from neighbours, strip text, discard evidence or invent precision."""

    def retry(self, text, confidence, first, second):
        """Run two same-frame retries against one archived primary observation."""
        record = observation(text, confidence, "auto")
        recognizer = RetryRecognizer([[first], [second]])
        retry_red_clocks([red_image()], [record], recognizer,
                         batch_size=32, min_confidence=.9, timestamp_format="auto")
        self.assertEqual(recognizer.calls, [])
        return record

    def test_agreeing_valid_retries_recover_and_retain_first_pass(self):
        """A new same-frame observation is accepted without rewriting raw evidence."""
        row = self.retry("10:33:281", .99, Result("10:33:28", .98), Result("10:33:28", .96))
        self.assertEqual(row["status"], "recognized")
        self.assertEqual(row["selected_text"], "10:33:28")
        self.assertEqual(row["raw_text"], "10:33:281")
        self.assertEqual(row["original_confidence"], .99)
        self.assertEqual(row["original_status"], "invalid_format")
        self.assertEqual(row["confidence"], .96)
        self.assertEqual(row["ocr_method"], "red_text_consensus")
        self.assertEqual(len(json.loads(row["ocr_retry_attempts"])), 2)

    def test_disagreement_invalid_format_and_low_confidence_do_not_recover(self):
        """Neither a single plausible retry nor two weak readings fill the gap."""
        for first, second in ((Result("10:33:28"), Result("10:33:29")),
                              (Result("10:33:28"), Result("bad")),
                              (Result("10:33:28", .89), Result("10:33:28")),
                              (Result("10:33:28", float("nan")), Result("10:33:28"))):
            with self.subTest(first=first.json, second=second.json):
                row = self.retry("10:33:281", .99, first, second)
                self.assertEqual(row["status"], "invalid_format")
                self.assertEqual(row["ocr_method"], "original")
                self.assertEqual(row["selected_text"], "10:33:281")

    def test_accepted_reading_is_not_retried(self):
        """Do not change successful observations even if preprocessing might disagree."""
        recognizer = RetryRecognizer([])
        record = observation("10:33:28.698", .99, "auto")
        retry_red_clocks([red_image()], [record], recognizer, batch_size=32,
                         min_confidence=.9, timestamp_format="auto")
        self.assertEqual(record["ocr_method"], "original")
        self.assertEqual(record["ocr_retry_attempts"], "[]")

    def test_no_red_text_skips_model_and_keeps_failure(self):
        """Do not hallucinate text from a gray/blank crop."""
        recognizer = RetryRecognizer([])
        record = observation("garbled", .99, "auto")
        retry_red_clocks([np.full((36, 220, 3), 70, np.uint8)], [record], recognizer,
                         batch_size=32, min_confidence=.9, timestamp_format="auto")
        self.assertEqual(record["status"], "invalid_format")
        self.assertTrue(all(row["status"] == "no_red_text" for row in json.loads(record["ocr_retry_attempts"])))

    def test_retry_preserves_fractional_suffix_and_rejects_wrong_result_count(self):
        """Bounding-box preprocessing keeps the entire red text, including decimals."""
        for method in ("red_contrast", "red_binary"):
            processed = red_clock_image(red_image(), method)
            self.assertGreater(processed.shape[1], 150)
            self.assertEqual(processed.shape[2], 3)
            self.assertTrue(np.all(processed[:8] == 255))
        row = self.retry("bad", .99, Result("10:33:28.698"), Result("10:33:28.698"))
        self.assertEqual(row["selected_text"], "10:33:28.698")
        with self.assertRaisesRegex(ValueError, "different number"):
            retry_red_clocks([red_image()], [observation("bad", .99, "auto")], RetryRecognizer([[]]),
                             batch_size=32, min_confidence=.9, timestamp_format="auto")

    def test_export_retains_audit_and_applies_video_precision_after_retry(self):
        """Retry success cannot fabricate a missing fractional suffix in the final CSV."""
        for retry_text, expected_status, recovered in (("10:33:28.698", "recognized", 1),
                                                       ("10:33:28", "unexpected_precision", 0)):
            with self.subTest(retry_text=retry_text), tempfile.TemporaryDirectory() as value:
                root = Path(value)
                video = root / "video.avi"
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 80))
                self.assertTrue(writer.isOpened())
                try:
                    for _ in range(4):
                        frame = np.full((80, 640, 3), 70, np.uint8)
                        cv2.putText(frame, "10:33:28.698", (240, 26), cv2.FONT_HERSHEY_SIMPLEX,
                                    .6, (0, 0, 255), 1, cv2.LINE_AA)
                        writer.write(frame)
                finally:
                    writer.release()
                recognizer = RetryRecognizer([[Result("bad"), *[Result("10:33:28.698")] * 3],
                                              [Result(retry_text)], [Result(retry_text)]])
                output = root / "export"
                extract_video(video, output, recognizer_provider=lambda: recognizer,
                              provenance={"release_id": "test"}, lamp_roi=None, progress=False)
                with (output / "frame_timestamps.csv").open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
                qc = json.loads((output / "qc.json").read_text())
                self.assertEqual(len(rows), 4)
                self.assertEqual(rows[0]["raw_text"], "bad")
                self.assertEqual(rows[0]["status"], expected_status)
                self.assertEqual(qc["ocr_retry_recovered_frame_count"], recovered)
                self.assertEqual(rows[0]["timestamp"], retry_text if recovered else "")
                self.assertEqual(rows[1]["ocr_method"], "original")
                self.assertEqual(rows[1]["timestamp_precision_s"], "0.001")


if __name__ == "__main__":
    unittest.main()
