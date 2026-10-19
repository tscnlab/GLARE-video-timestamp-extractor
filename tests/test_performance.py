"""Check profiling arithmetic and portable, limited resource diagnostics."""

import os
import subprocess
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from glare_video_timestamps.performance import (
    PerformanceRecorder, cpu_model, recognizer_metadata, resource_metadata,
)


class PerformanceTests(unittest.TestCase):
    """Verify measured scopes without depending on machine speed or hardware."""

    def test_stage_and_batch_accounting(self):
        """First and tail batches contribute once, with distinct CPU/wall clocks."""
        with patch("glare_video_timestamps.performance.time.perf_counter", side_effect=[10, 11, 13, 20]), \
                patch("glare_video_timestamps.performance.time.process_time", side_effect=[100, 112]), \
                patch("glare_video_timestamps.performance.peak_rss_bytes", return_value=2048):
            recorder = PerformanceRecorder()
            with recorder.measure("video_decoding"):
                pass
            recorder.prediction(2, 4)
            recorder.prediction(1, 1)
            result = recorder.snapshot(3)
        self.assertEqual(result["wall_seconds_before_publication"], 10)
        self.assertEqual(result["process_cpu_seconds_before_publication"], 12)
        self.assertEqual(result["mean_process_cpu_cores_before_publication"], 1.2)
        self.assertEqual(result["stage_wall_seconds"]["video_decoding"], 2)
        self.assertEqual(result["stage_wall_seconds"]["ocr_inference"], 5)
        self.assertEqual(result["other_wall_seconds"], 3)
        self.assertEqual(result["ocr_frames_per_second"], .6)
        self.assertEqual(result["ocr_batches"]["first_batch"], {"frame_count": 2, "wall_seconds": 4})
        self.assertEqual(result["ocr_batches"]["subsequent_frames_per_second"], 1)

    def test_single_batch_does_not_claim_subsequent_throughput(self):
        """A short clip with only one batch has no warmed-batch measurement."""
        recorder = PerformanceRecorder()
        recorder.prediction(2, 1)
        result = recorder.snapshot(2)
        self.assertEqual(result["ocr_batches"]["batch_count"], 1)
        self.assertEqual(result["ocr_batches"]["subsequent_frame_count"], 0)
        self.assertIsNone(result["ocr_batches"]["subsequent_frames_per_second"])

    def test_resource_metadata_is_allowlisted_and_handles_missing_affinity(self):
        """Unavailable OS diagnostics do not fail extraction or expose all env vars."""
        environment = {"SLURM_CPUS_PER_TASK": "10", "OMP_NUM_THREADS": "2",
                       "PRIVATE_TOKEN": "do-not-save", "APPTAINER_CONTAINER": "/private/image.sif",
                       "GLARE_CONTAINER_SHA256": "a" * 64}
        with patch.dict(os.environ, environment, clear=True), \
                patch("os.sched_getaffinity", side_effect=OSError("unsupported"), create=True), \
                patch("glare_video_timestamps.performance.cpu_model", return_value="test CPU"):
            result = resource_metadata()
        self.assertIsNone(result["cpu_affinity"])
        self.assertIsNone(result["allowed_logical_cpu_count"])
        self.assertEqual(result["environment"], {"SLURM_CPUS_PER_TASK": "10", "OMP_NUM_THREADS": "2"})
        self.assertEqual(result["container_image"], "image.sif")
        self.assertEqual(result["container_sha256"], "a" * 64)

    def test_resource_metadata_records_affinity_and_rejects_invalid_hash(self):
        """Allowed CPUs remain distinguishable from the host's total CPU count."""
        with patch.dict(os.environ, {"GLARE_CONTAINER_SHA256": "not-a-digest"}, clear=True), \
                patch("os.sched_getaffinity", return_value={3, 1}, create=True), \
                patch("os.cpu_count", return_value=16), \
                patch("glare_video_timestamps.performance.cpu_model", return_value=None):
            result = resource_metadata()
        self.assertEqual(result["cpu_affinity"], [1, 3])
        self.assertEqual(result["allowed_logical_cpu_count"], 2)
        self.assertEqual(result["logical_cpu_count"], 16)
        self.assertIsNone(result["container_sha256"])

    def test_cpu_model_query_failure_is_optional(self):
        """A missing/timed-out platform tool falls back without blocking extraction."""
        with patch("glare_video_timestamps.performance.platform.system", return_value="Darwin"), \
                patch("glare_video_timestamps.performance.subprocess.run",
                      side_effect=subprocess.TimeoutExpired("sysctl", 2)), \
                patch("glare_video_timestamps.performance.platform.processor", return_value="fallback CPU"):
            self.assertEqual(cpu_model(), os.environ.get("PROCESSOR_IDENTIFIER") or "fallback CPU")

    def test_backend_options_are_best_effort_and_never_change_recognizer(self):
        """Only exposed scalar configuration is recorded; custom backends work too."""
        recognizer = type("Recognizer", (), {
            "_common_args": {"cpu_threads": 10, "enable_mkldnn": False, "secret": "ignore"}
        })()
        self.assertEqual(recognizer_metadata(recognizer), {"cpu_threads": 10, "enable_mkldnn": False})
        self.assertEqual(recognizer_metadata(object()), {})

    def test_resolved_backend_mode_distinguishes_mkldnn_fallback(self):
        """A true requested flag must not be mistaken for confirmed acceleration."""
        recognizer = SimpleNamespace(
            _common_args={"enable_mkldnn": True},
            paddlex_predictor=SimpleNamespace(runner=SimpleNamespace(_config={"run_mode": "paddle", "cpu_threads": 2})))
        options = recognizer_metadata(recognizer)
        self.assertTrue(options["enable_mkldnn"])
        self.assertEqual(options["resolved_run_mode"], "paddle")
        self.assertEqual(options["resolved_cpu_threads"], 2)


if __name__ == "__main__":
    unittest.main()
