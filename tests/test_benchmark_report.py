"""Keep archived benchmark reporting honest about failures and MKL-DNN fallback."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from glare_video_timestamps.provenance import PROJECT_ROOT


spec = importlib.util.spec_from_file_location("benchmark_report", PROJECT_ROOT / "benchmarks/summarize.py")
report_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report_module)


class BenchmarkReportTests(unittest.TestCase):
    """Generate tables from JSON only, without another model/benchmark run."""

    def test_report_retains_failed_and_incompatible_trials_and_resolved_backend(self):
        """An enabled request falling back to paddle must not be called MKL-DNN."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            folder = root / "fixture"
            folder.mkdir()
            settings = {"cpu_threads": 2, "batch_size": 16, "enable_mkldnn": True}
            saved = {"complete": True, "sweep": "mkldnn", "trials": [
                {"settings": settings, "status": "completed", "comparison": {"status": "incompatible"},
                 "metrics": {"extraction_wall_seconds": 12, "frames_per_second": 4,
                             "ocr_backend_options": {"resolved_run_mode": "paddle"}}},
                {"settings": settings, "status": "failed", "folder": "trial-002", "error": "unsupported"}]}
            (folder / "benchmark_summary.json").write_text(json.dumps(saved))
            text = report_module.render_report(root)
            self.assertIn("| on | paddle | 1/2 | 12.00 |", text)
            self.assertIn("failed, incompatible", text)
            self.assertIn("unsupported", text)
            self.assertIn("Preliminary timing evidence only", text)
            self.assertIn("Summary SHA-256", text)

    def test_missing_archive_fails_instead_of_inventing_results(self):
        """Regeneration requires actual saved benchmark summaries."""
        with tempfile.TemporaryDirectory() as value, self.assertRaisesRegex(ValueError, "No benchmark"):
            report_module.render_report(Path(value))

    def test_interrupted_validation_stays_visible_without_candidate_timings(self):
        """An unfinished slow reference must not break or look like a passed report."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            folder = root / "partial"
            folder.mkdir()
            (folder / "validation_summary.json").write_text(json.dumps({"complete": False}))
            text = report_module.render_report(root)
            self.assertIn("Incomplete validation", text)
            self.assertIn("Complete: **False**", text)


if __name__ == "__main__":
    unittest.main()
