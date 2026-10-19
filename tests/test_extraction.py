"""Verify real decoding, per-frame gaps, precision detection and export integrity."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from glare_video_timestamps.extraction import DEFAULT_CPU_THREADS, create_recognizer, extract_video, matching_export


class Result:
    """Mimic the public recognition result contract without invoking neural OCR."""

    def __init__(self, text, confidence=.99):
        """Store one deterministic text result and score."""
        self.json = {"res": {"rec_text": text, "rec_score": confidence}}


class Recognizer:
    """Return planned OCR observations in decoder order across arbitrary batches."""

    def __init__(self, readings):
        """Initialize deterministic observations and consumed-frame counter."""
        self.readings = readings
        self.offset = 0

    def predict(self, images, batch_size):
        """Return exactly one planned result per provided crop."""
        results = self.readings[self.offset:self.offset + len(images)]
        self.offset += len(images)
        return results


def make_video(path, frame_count=4):
    """Write a tiny decodable AVI fixture with a known consecutive frame count."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 80))
    if not writer.isOpened():
        raise RuntimeError("MJPG test-video encoder unavailable")
    try:
        for frame in range(frame_count):
            writer.write(np.full((80, 640, 3), 50 + frame * 10, dtype=np.uint8))
    finally:
        writer.release()


class ExportTests(unittest.TestCase):
    """Exercise meaningful timestamp and integrity invariants with real video IO."""

    provenance = {"version": "0.1.0", "release_id": "test", "is_release": False}

    def setUp(self):
        """Create an isolated video/output location for each measurement test."""
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.video = self.root / "input.avi"
        self.output = self.root / "export"
        make_video(self.video)

    def tearDown(self):
        """Remove only the test-owned temporary directory."""
        self.temp.cleanup()

    def export(self, readings, **kwargs):
        """Run real decoding with deterministic OCR and return CSV/QC/manifest."""
        manifest = extract_video(self.video, self.output, progress=False,
                                 recognizer_provider=lambda: Recognizer(readings),
                                 provenance=self.provenance, lamp_roi=None, **kwargs)
        with (self.output / "frame_timestamps.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        qc = json.loads((self.output / "qc.json").read_text())
        return rows, qc, manifest

    def test_one_row_per_frame_and_explicit_ocr_gaps(self):
        """Failed observations never drop frame indices or invent timestamps."""
        rows, qc, manifest = self.export([
            Result("14:49:31"), Result("garbled"), Result("14:49:31", .5), Result("14:49:32")
        ], batch_size=3)
        self.assertEqual([row["frame_index"] for row in rows], ["0", "1", "2", "3"])
        self.assertEqual([row["timestamp"] for row in rows], ["14:49:31", "", "", "14:49:32"])
        self.assertEqual(rows[0]["timestamp_precision_s"], "1")
        self.assertEqual(rows[1]["raw_text"], "garbled")
        self.assertEqual(qc["recognized_frame_count"], 2)
        self.assertEqual(manifest["input_video_identity"]["sha256_scope"], "full_file")
        self.assertFalse(manifest["extraction_config"]["interpolation"])

    def test_missing_millisecond_suffix_is_rejected_not_padded(self):
        """Video-level precision protects against plausible truncated OCR."""
        rows, qc, _ = self.export([Result("10:33:28.698"), Result("10:33:28"),
                                  Result("10:33:28.764"), Result("10:33:28.800")])
        self.assertEqual(qc["detected_fraction_digits"], 3)
        self.assertEqual(rows[1]["status"], "unexpected_precision")
        self.assertEqual(rows[1]["timestamp"], "")
        self.assertEqual(rows[0]["timestamp"], "10:33:28.698")
        self.assertEqual(rows[3]["timestamp"], "10:33:28.800")

    def test_known_precision_never_adds_a_missing_fraction(self):
        """An explicitly millisecond run cannot turn a second reading into .000."""
        rows, qc, _ = self.export([Result("10:33:28")] * 4, fraction_digits=3)
        self.assertEqual(qc["recognized_frame_count"], 0)
        self.assertTrue(all(row["timestamp"] == "" for row in rows))
        self.assertEqual(qc["quality_status"], "warning")

    def test_midnight_and_backward_readings_remain_auditable(self):
        """Natural rollover and other backward readings are distinguished, not fixed."""
        rows, qc, _ = self.export([Result("23:59:59"), Result("00:00:00"),
                                  Result("00:00:02"), Result("00:00:01")])
        self.assertEqual(rows[1]["sequence_warning"], "midnight_rollover")
        self.assertEqual(rows[3]["sequence_warning"], "timestamp_moved_backwards")
        self.assertEqual(rows[3]["timestamp"], "00:00:01")
        self.assertEqual(qc["midnight_rollover_count"], 1)
        self.assertEqual(qc["backwards_timestamp_count"], 1)

    def test_complete_export_is_reused_without_loading_ocr(self):
        """Matching source/config and artifact hashes are required before reuse."""
        _, _, first = self.export([Result("14:49:31")] * 4)
        provider = Mock(side_effect=RuntimeError("must not load OCR"))
        reused = extract_video(self.video, self.output, progress=False,
                               recognizer_provider=provider, provenance=self.provenance, lamp_roi=None)
        self.assertTrue(reused["reused"])
        self.assertEqual(reused["performance"], first["performance"])
        provider.assert_not_called()
        (self.output / "frame_timestamps.csv").write_text("altered")
        self.assertIsNone(matching_export(self.output, first["input_video_identity"], first["extraction_config"]))
        with self.assertRaises(FileExistsError):
            extract_video(self.video, self.output, progress=False, provenance=self.provenance)

    def test_profile_times_lazy_predictions_and_preserves_output_hashes(self):
        """Profiling consumes no extra OCR, counts partial batches, and changes no CSV/QC."""
        readings = [Result("14:49:31")] * 4
        _, _, baseline = self.export(readings, batch_size=3)
        clock = [0.0]

        class LazyRecognizer(Recognizer):
            """Advance a deterministic clock only when prediction is consumed."""

            def predict(self, images, batch_size):
                """Simulate one second of OCR work per crop, without sleeping."""
                clock[0] += len(images)
                yield from super().predict(images, batch_size)

        recognizer = LazyRecognizer(readings)
        with patch("glare_video_timestamps.performance.time.perf_counter", side_effect=lambda: clock[0]):
            result = extract_video(self.video, self.output, progress=False,
                                   recognizer_provider=lambda: recognizer, provenance=self.provenance,
                                   lamp_roi=None, batch_size=3, overwrite=True)
        saved = json.loads((self.output / "manifest.json").read_text())
        profile = result["performance"]
        self.assertEqual(recognizer.offset, 4)
        self.assertEqual(profile["stage_wall_seconds"]["ocr_inference"], 4)
        self.assertEqual(profile["ocr_batches"]["first_batch"]["frame_count"], 3)
        self.assertEqual(profile["ocr_batches"]["batch_count"], 2)
        self.assertEqual(profile["ocr_batches"]["subsequent_frame_count"], 1)
        self.assertEqual(profile["ocr_batches"]["subsequent_frames_per_second"], 1)
        self.assertEqual(saved["performance"], profile)
        self.assertEqual(result["output_hashes"], baseline["output_hashes"])
        self.assertEqual(profile["stage_wall_seconds"]["lamp_detection"], 0)
        self.assertNotIn("performance", result["extraction_config"])

    def test_failed_overwrite_preserves_previous_complete_bundle(self):
        """A decoding problem cannot replace a valid previously published CSV."""
        self.export([Result("14:49:31")] * 4)
        previous = (self.output / "frame_timestamps.csv").read_bytes()
        import glare_video_timestamps.extraction as module
        original = module.video_metadata

        def wrong_count(video):
            """Simulate container metadata reporting missing frames."""
            info = original(video)
            info["reported_frame_count"] = 8
            return info

        with patch.object(module, "video_metadata", side_effect=wrong_count):
            with self.assertRaisesRegex(ValueError, "Decoding stopped"):
                self.export([Result("14:49:31")] * 4, overwrite=True)
        self.assertEqual((self.output / "frame_timestamps.csv").read_bytes(), previous)

    def test_bounded_test_is_explicit_and_can_clip_to_source_end(self):
        """Short tests declare their scope and retain the actual decoded count."""
        rows, _, manifest = self.export(
            [Result("14:49:31")] * 2,
            test_duration_frames=2,
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(manifest["extraction_scope"], "bounded_test")
        self.assertIsNone(manifest["input_video_identity"]["sha256"])
        self.assertEqual(manifest["extraction_config"]["test_duration_frames"], 2)
        self.assertEqual(manifest["performance"]["stage_wall_seconds"]["input_hashing"], 0)

    def test_bounded_test_can_start_at_an_absolute_source_frame(self):
        """A selected segment retains its original zero-based frame indices."""
        rows, _, manifest = self.export(
            [Result("14:49:31"), Result("14:49:32")],
            test_start_frame=2,
        )
        self.assertEqual([row["frame_index"] for row in rows], ["2", "3"])
        self.assertEqual(manifest["extraction_config"]["test_start_frame"], 2)

        self.assertIsNone(manifest["extraction_config"]["test_duration_frames"])

    def test_roi_validation_precedes_model_loading(self):
        """Incompatible image geometry yields an actionable error before inference."""
        provider = Mock()
        with self.assertRaisesRegex(ValueError, "exceeds"):
            extract_video(self.video, self.output, roi=(600, 2, 220, 36),
                          recognizer_provider=provider, provenance=self.provenance)
        provider.assert_not_called()

    def test_cpu_options_are_validated_before_loading_or_writing(self):
        """Invalid CPU settings cannot initialize OCR or create an output folder."""
        for settings in ({"cpu_threads": 0}, {"cpu_threads": True},
                         {"cpu_threads": 1.5}, {"enable_mkldnn": "false"}):
            provider = Mock()
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                extract_video(self.video, self.output, recognizer_provider=provider, **settings)
            provider.assert_not_called()
            self.assertFalse(self.output.exists())

    def test_cpu_options_are_recorded_and_prevent_wrong_cache_reuse(self):
        """Changing thread count or acceleration requires a new bundle/overwrite."""
        _, _, manifest = self.export([Result("14:49:31")] * 4, cpu_threads=2)
        self.assertEqual(manifest["extraction_config"]["cpu_threads"], 2)
        self.assertFalse(manifest["extraction_config"]["enable_mkldnn"])
        for settings in ({"cpu_threads": 4}, {"cpu_threads": 2, "enable_mkldnn": True}):
            with self.subTest(settings=settings), self.assertRaises(FileExistsError):
                self.export([Result("14:49:31")] * 4, **settings)

    def test_recognizer_receives_explicit_cpu_options_and_legacy_defaults(self):
        """Both direct API settings and unchanged defaults reach PaddleOCR."""
        factory = Mock()
        with patch.dict(sys.modules, {"paddleocr": SimpleNamespace(TextRecognition=factory)}):
            create_recognizer(cpu_threads=4, enable_mkldnn=True)
            self.assertEqual(factory.call_args.kwargs["cpu_threads"], 4)
            self.assertTrue(factory.call_args.kwargs["enable_mkldnn"])
            create_recognizer()
            self.assertEqual(factory.call_args.kwargs["cpu_threads"], DEFAULT_CPU_THREADS)
            self.assertFalse(factory.call_args.kwargs["enable_mkldnn"])


if __name__ == "__main__":
    unittest.main()
