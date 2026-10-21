"""Verify CPU sweep isolation, bounded execution and scientific comparisons."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from glare_video_timestamps.benchmark import BASELINE, main, run_trial, trial_plan, validate_affinity
from glare_video_timestamps.comparison import compare_bundles
from glare_video_timestamps.extraction import extract_video, write_json
from glare_video_timestamps.provenance import sha256_file
from test_extraction import Recognizer, Result, make_video


class BenchmarkTests(unittest.TestCase):
    """Keep automated benchmarks sequential, fresh, reproducible and auditable."""

    def test_sweeps_change_one_axis_and_have_seeded_balanced_repetitions(self):
        """Screen a short list, not an exhaustive CPU/batch/MKL-DNN grid."""
        plan = trial_plan("threads", 10, 32, False, 3, 0)
        self.assertEqual(plan, trial_plan("threads", 10, 32, False, 3, 0))
        self.assertEqual(len(plan), 12)
        for repeat in range(1, 4):
            cases = [item["settings"] for item in plan if item["repeat"] == repeat]
            self.assertEqual(sorted(item["cpu_threads"] for item in cases), [1, 2, 4, 8])
            self.assertTrue(all(item["batch_size"] == 32 and not item["enable_mkldnn"] for item in cases))
        batches = trial_plan("batch-size", 2, 32, False, 1, 0)
        self.assertEqual(sorted(item["settings"]["batch_size"] for item in batches), [16, 32, 64, 128])
        self.assertTrue(all(item["settings"]["cpu_threads"] == 2 for item in batches))
        self.assertEqual(len(trial_plan("mkldnn", 2, 64, False, 1, 0)), 2)

    def test_enabled_thread_and_batch_sweeps_keep_mkldnn_and_other_axis_fixed(self):
        """Retune one axis with acceleration on, without changing the reference."""
        for sweep, axis, values in (("threads", "cpu_threads", [1, 2, 4, 8]),
                                    ("batch-size", "batch_size", [16, 32, 64, 128])):
            with self.subTest(sweep=sweep):
                plan = trial_plan(sweep, 8, 16, True, 3, 0)
                self.assertEqual(plan, trial_plan(sweep, 8, 16, True, 3, 0))
                self.assertEqual(len(plan), 12)
                for repeat in range(1, 4):
                    cases = [item["settings"] for item in plan if item["repeat"] == repeat]
                    self.assertEqual(sorted(item[axis] for item in cases), values)
                    self.assertTrue(all(item["enable_mkldnn"] for item in cases))
                    fixed_axis = "batch_size" if sweep == "threads" else "cpu_threads"
                    self.assertTrue(all(item[fixed_axis] == (16 if sweep == "threads" else 8)
                                        for item in cases))
        self.assertEqual(BASELINE, {"cpu_threads": 10, "batch_size": 32, "enable_mkldnn": False})

    def test_affinity_preflight_rejects_unrestricted_or_insufficient_masks(self):
        """Do not pretend that a requested Slurm CPU budget guarantees binding."""
        with patch("os.sched_getaffinity", return_value=set(range(10)), create=True):
            validate_affinity(10, 10)
        with patch("os.sched_getaffinity", return_value=set(range(128)), create=True):
            with self.assertRaisesRegex(ValueError, "expected at most 10"):
                validate_affinity(10, 10)
        with patch("os.sched_getaffinity", return_value={0, 1}, create=True):
            with self.assertRaisesRegex(ValueError, "request 10 inference"):
                validate_affinity(10, 10)
        with patch("os.sched_getaffinity", side_effect=OSError("unsupported"), create=True):
            with self.assertRaisesRegex(ValueError, "Cannot verify"):
                validate_affinity(10, 10)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            validate_affinity(0, 10)

    def test_bad_binding_stops_before_creating_outputs_or_loading_ocr(self):
        """The HPC guard fails fast rather than wasting a full sweep on the node."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            output = root / "output"
            with patch("os.sched_getaffinity", return_value=set(range(128)), create=True), \
                    patch("glare_video_timestamps.benchmark.run_trial") as run, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--sweep", "batch-size", "--cpu-threads", "8", "--input", str(root / "unused.avi"),
                      "--output-folder", str(output), "--test-duration-frames", "512", "--max-affinity-cpus", "10"])
            run.assert_not_called()
            self.assertFalse(output.exists())

    def test_unbound_mode_cannot_disable_an_explicit_affinity_guard(self):
        """Contradictory placement policies fail instead of silently bypassing checks."""
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--sweep", "threads", "--input", "unused.avi", "--output-folder", "unused",
                  "--test-duration-frames", "512", "--unbound-screening", "--max-affinity-cpus", "10"])

    def test_unbound_mode_records_wide_affinity_without_relaxing_correctness(self):
        """A 128-CPU mask is allowed, but confidence and semantic differences still fail."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            video = root / "video.avi"
            video.touch()
            output = root / "output"
            metrics = {"frames_per_second": 2, "extraction_wall_seconds": 2,
                       "process_wall_seconds": 3, "mkldnn_effective": False}
            with patch("os.sched_getaffinity", return_value=set(range(128)), create=True), \
                    patch("glare_video_timestamps.benchmark.validate_affinity") as check_affinity, \
                    patch("glare_video_timestamps.benchmark.run_trial", return_value=(root / "bundle", metrics)) as run, \
                    patch("glare_video_timestamps.benchmark.verified_manifest"), \
                    patch("glare_video_timestamps.benchmark.compare_bundles", side_effect=[
                        {"status": "confidence_only"}, {"status": "different"}]) as compare, \
                    contextlib.redirect_stdout(io.StringIO()):
                code = main(["--sweep", "mkldnn", "--cpu-threads", "8", "--input", str(video),
                             "--output-folder", str(output), "--reference-folder", str(root / "ref"),
                             "--test-duration-frames", "512", "--unbound-screening"])
            report = json.loads((output / "benchmark_summary.json").read_text())
            check_affinity.assert_not_called()
            self.assertEqual(run.call_count, 2)
            self.assertEqual(compare.call_count, 2)
            self.assertEqual(code, 1)
            self.assertTrue(report["complete"])
            self.assertEqual(report["cpu_placement_policy"], "unbound_screening")
            self.assertIsNone(report["max_affinity_cpus"])
            self.assertEqual(report["runtime"]["resources"]["allowed_logical_cpu_count"], 128)
            self.assertEqual([item["comparison"]["status"] for item in report["trials"]],
                             ["confidence_only", "different"])
            self.assertFalse(report["all_trials_identical"])

    def test_existing_root_and_unbounded_inputs_are_rejected(self):
        """A benchmark cannot reuse exports, overwrite data, or start a full video accidentally."""
        with tempfile.TemporaryDirectory() as value, contextlib.redirect_stderr(io.StringIO()):
            root = Path(value)
            video = root / "video.avi"
            video.touch()
            arguments = ["--sweep", "threads", "--input", str(video), "--output-folder", str(root)]
            for extra in ([], ["--test-duration-frames", "10"],
                          ["--test-duration-frames", "10", "--overwrite"]):
                with self.assertRaises(SystemExit):
                    main(arguments + extra)

    def test_trial_uses_fresh_interpreter_and_controls_only_child_environment(self):
        """One subprocess is launched and all flags/logs stay per-trial."""
        with tempfile.TemporaryDirectory() as value:
            folder = Path(value) / "trial"
            with patch.dict(os.environ, {"OMP_NUM_THREADS": "1"}), \
                    patch("glare_video_timestamps.benchmark.subprocess.run") as run:
                run.return_value.returncode = 9
                with self.assertRaisesRegex(RuntimeError, "exited 9"):
                    run_trial(["--input", "video.avi"], folder,
                              {**BASELINE, "cpu_threads": 4}, False)
                self.assertEqual(os.environ["OMP_NUM_THREADS"], "1")
                self.assertEqual(run.call_args.kwargs["env"]["OMP_NUM_THREADS"], "4")
                self.assertEqual(run.call_args.kwargs["env"]["MKL_NUM_THREADS"], "4")
                self.assertIn("--no-mkldnn", run.call_args.args[0])
                self.assertTrue((folder / "run.log").is_file())
                with self.assertRaises(FileExistsError):
                    run_trial([], folder, BASELINE, True)
                run.assert_called_once()

    def test_runner_retains_failures_and_finishes_remaining_candidates(self):
        """Unsupported candidates do not lose successful timings or look like winners."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            video = root / "video.avi"
            video.touch()
            output = root / "output"
            metrics = {"frames_per_second": 2, "extraction_wall_seconds": 2,
                       "process_wall_seconds": 3, "mkldnn_effective": False}
            fake_success = (root / "bundle", metrics)
            with patch("glare_video_timestamps.benchmark.run_trial", side_effect=[
                    RuntimeError("unsupported"), fake_success]), \
                    patch("glare_video_timestamps.benchmark.verified_manifest"), \
                    patch("glare_video_timestamps.benchmark.compare_bundles", return_value={"status": "identical"}), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = main(["--sweep", "mkldnn", "--input", str(video), "--reference-folder", str(root / "ref"),
                             "--output-folder", str(output), "--test-duration-frames", "10"])
            report = json.loads((output / "benchmark_summary.json").read_text())
            self.assertEqual(code, 1)
            self.assertTrue(report["complete"])
            self.assertEqual([item["status"] for item in report["trials"]], ["failed", "completed"])
            self.assertFalse(report["all_trials_identical"])
            self.assertEqual(len(report["candidates"]), 2)


class ComparisonTests(unittest.TestCase):
    """Use real decoder output to distinguish exact, confidence and semantic changes."""

    def setUp(self):
        """Create independent comparable bundles with explicit inference settings."""
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.video = self.root / "video.avi"
        make_video(self.video)
        self.before, self.after = self.root / "before", self.root / "after"
        for folder, threads in ((self.before, 10), (self.after, 2)):
            extract_video(self.video, folder, provenance={"release_id": "test"},
                          recognizer_provider=lambda: Recognizer([Result("14:49:31")] * 4),
                          cpu_threads=threads, lamp_roi=None, progress=False)

    def tearDown(self):
        """Remove only the fixture's own temporary files."""
        self.temp.cleanup()

    def refresh_hash(self, name):
        """Keep a deliberately changed candidate internally valid for comparison."""
        manifest = json.loads((self.after / "manifest.json").read_text())
        manifest["output_hashes"][name] = sha256_file(self.after / name)
        write_json(self.after / "manifest.json", manifest)

    def test_identical_artifacts_allow_cpu_settings_to_differ(self):
        """Tuning settings are expected to vary; scientific results must not."""
        self.assertEqual(compare_bundles(self.before, self.after)["status"], "identical")

    def test_confidence_only_changes_require_review(self):
        """Numerical score changes are not hidden even when timestamps match."""
        path = self.after / "frame_timestamps.csv"
        path.write_text(path.read_text().replace("0.99", "0.98"))
        self.refresh_hash(path.name)
        result = compare_bundles(self.before, self.after)
        self.assertEqual(result["status"], "confidence_only")
        self.assertEqual(result["frame_timestamps"]["confidence_changed_rows"], 4)

    def test_timestamp_and_missing_frame_changes_are_not_accepted(self):
        """Changed OCR or coverage cannot pass as an equivalent speedup."""
        path = self.after / "frame_timestamps.csv"
        path.write_text(path.read_text().replace("14:49:31", "14:49:32"))
        self.refresh_hash(path.name)
        self.assertEqual(compare_bundles(self.before, self.after)["status"], "different")
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[:-1]) + "\n")
        self.refresh_hash(path.name)
        self.assertGreater(compare_bundles(self.before, self.after)["frame_timestamps"]["different_rows"], 0)

    def test_changed_scientific_config_or_corrupted_outputs_are_rejected(self):
        """A different crop/window or invalid bundle is not a valid reference comparison."""
        manifest = json.loads((self.after / "manifest.json").read_text())
        manifest["extraction_config"]["scale"] = 4
        write_json(self.after / "manifest.json", manifest)
        self.assertEqual(compare_bundles(self.before, self.after)["status"], "incompatible")
        (self.after / "qc.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            compare_bundles(self.before, self.after)


if __name__ == "__main__":
    unittest.main()
