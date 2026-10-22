"""Check bounded CPU video processes without downloading or running OCR models."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from glare_video_timestamps.batch import extract_inputs, run_video_process
from glare_video_timestamps.cli import main
from glare_video_timestamps.comparison import verified_manifest
from glare_video_timestamps.light import LightConfig
from glare_video_timestamps.provenance import PROJECT_ROOT
from test_extraction import Recognizer, Result, make_video


class ParallelTests(unittest.TestCase):
    """Keep outputs/resume safe and give each video a separate native runtime."""

    def test_fresh_parallel_exports_match_serial_with_deterministic_ocr(self):
        """Exercise real worker decoding/JSON transport, with no neural-model download."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            raw, fake = root / "raw", root / "fake"
            raw.mkdir()
            fake.mkdir()
            (fake / "paddleocr.py").write_text(
                "import os\nfrom types import SimpleNamespace\n"
                "class TextRecognition:\n"
                "    def __init__(self, **options):\n"
                "        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):\n"
                "            assert os.environ[key] == '1', key\n"
                "    def predict(self, images, batch_size):\n"
                "        return [SimpleNamespace(json={'res': {'rec_text': '14:49:31', 'rec_score': .99}}) for image in images]\n")
            for name in ("300", "301"):
                (raw / name).mkdir()
                make_video(raw / name / "recording.avi")
            thread_keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
            for workers, folder in ((1, "serial"), (2, "parallel")):
                environment = {**os.environ, "PYTHONPATH": str(fake), "SLURM_CPUS_PER_TASK": "2",
                               **{key: "1" if workers == 1 else "99" for key in thread_keys}}
                process = subprocess.run(
                    [sys.executable, str(PROJECT_ROOT / "extract_video_timestamps.py"),
                     "--input", str(raw), "--recursive", "--output-folder", str(root / folder),
                     "--workers", str(workers), "--cpu-threads", "1", "--expected-videos", "2",
                     "--no-light-detection", "--no-progress"],
                    cwd=root, env=environment, text=True, capture_output=True, check=False)
                self.assertEqual(process.returncode, 0, process.stderr)
                summary = json.loads(process.stdout)
                self.assertFalse(summary["errors"])
                self.assertTrue(all(not item["reused"] for item in summary["exports"]))
            for name in ("300", "301"):
                before = verified_manifest(root / "serial" / name)
                after = verified_manifest(root / "parallel" / name)
                self.assertEqual(before["output_hashes"], after["output_hashes"])
                self.assertEqual(after["decoded_frame_count"], 4)
                resources = after["runtime"]["resources"]["environment"]
                self.assertTrue(all(resources[key] == "1" for key in thread_keys))

    def test_real_workers_reuse_verified_bundles_and_keep_other_video_errors(self):
        """Actual child interpreters reuse two exports and report a broken third input."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            raw, output = root / "raw", root / "exports"
            raw.mkdir()
            for name in ("300", "301"):
                (raw / name).mkdir()
                make_video(raw / name / "recording.avi")
            options = {"cpu_threads": 1, "lamp_roi": None, "lamp_config": LightConfig(), "progress": False}
            provenance = {"release_id": "parallel-test"}
            extract_inputs([raw], output, recursive=True, provenance=provenance,
                           recognizer_provider=lambda: Recognizer([Result("14:49:31")] * 8), **options)
            before = {name: verified_manifest(output / name)["output_hashes"] for name in ("300", "301")}
            (raw / "302").mkdir()
            (raw / "302" / "broken.avi").touch()
            with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "2"}):
                result = extract_inputs([raw], output, recursive=True, workers=2,
                                        expected_videos=3, provenance=provenance, **options)
            self.assertEqual([item["output_bundle"] for item in result["exports"]], ["300", "301"])
            self.assertTrue(all(item["reused"] for item in result["exports"]))
            self.assertEqual(len(result["errors"]), 1)
            self.assertEqual(result["errors"][0]["output_bundle"], "302")
            self.assertIn("Cannot open video", result["errors"][0]["error"])
            self.assertEqual(result["execution"]["workers_used"], 2)
            self.assertEqual(result["performance"]["fresh_frame_count"], 0)
            self.assertEqual(result["performance"]["process_cpu_scope"], "coordinator_only")
            for name in before:
                self.assertEqual(verified_manifest(output / name)["output_hashes"], before[name])
            for item in result["exports"] + result["errors"]:
                self.assertTrue((output / item["log"]).is_file())
            self.assertTrue((output / "batch_summary.json").is_file())

    def test_process_supervisors_are_bounded_and_summary_has_stable_order(self):
        """Only two video tasks overlap even when four inputs are queued."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            for name in ("a", "b", "c", "d"):
                (root / f"{name}.avi").touch()
            barrier, lock = threading.Barrier(2), threading.Lock()
            active, maximum = 0, 0

            def fake_process(video, destination, output, run_folder, provenance, options):
                """Synchronize pairs to measure overlap without starting OCR."""
                nonlocal active, maximum
                with lock:
                    active += 1
                    maximum = max(maximum, active)
                barrier.wait(timeout=5)
                with lock:
                    active -= 1
                return {"export": {"output_bundle": destination.name, "frame_count": 4,
                                   "process_cpu_seconds": 1, "reused": False, "log": "fixture.log"}}

            with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "2"}), \
                    patch("glare_video_timestamps.batch.run_video_process", side_effect=fake_process):
                result = extract_inputs([root], root / "exports", workers=2,
                                        cpu_threads=1, provenance={"release_id": "test"})
            self.assertEqual(maximum, 2)
            self.assertEqual([item["output_bundle"] for item in result["exports"]], ["a", "b", "c", "d"])
            self.assertEqual(result["performance"]["fresh_frame_count"], 16)

    def test_worker_failures_retain_log_and_thread_caps_stay_child_only(self):
        """A crashed worker is a structured error, not a successful or lost video."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            with patch.dict(os.environ, {"OMP_NUM_THREADS": "99"}), \
                    patch("glare_video_timestamps.batch.subprocess.run") as run:
                run.return_value.returncode = 7
                result = run_video_process(root / "a.avi", root / "output/a", root / "output",
                                           root / "output/.runs/test", {"release_id": "test"},
                                           {"cpu_threads": 2, "lamp_config": LightConfig(),
                                            "model_dir": root / "model"})
                self.assertEqual(os.environ["OMP_NUM_THREADS"], "99")
                for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    self.assertEqual(run.call_args.kwargs["env"][name], "2")
                request = json.loads(run.call_args.kwargs["input"])
                self.assertEqual(request["options"]["lamp_config"]["min_edge"], 5)
                self.assertEqual(request["options"]["model_dir"], str(root / "model"))
                self.assertIn("Worker exited 7", result["error"]["error"])
                self.assertTrue((root / "output" / result["error"]["log"]).is_file())

    def test_bad_controls_and_wrong_inventory_fail_before_outputs_or_workers(self):
        """Wrong cohort roots and accidental CPU oversubscription fail early."""
        with tempfile.TemporaryDirectory() as value:
            root, output = Path(value), Path(value) / "exports"
            for name in ("a", "b"):
                (root / f"{name}.avi").touch()
            cases = ({"workers": 0}, {"workers": True}, {"expected_videos": 24},
                     {"expected_videos": 0}, {"workers": 2, "device": "gpu:0"},
                     {"workers": 2, "recognizer_provider": lambda: None},
                     {"workers": 2, "cpu_threads": 2})
            with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "2"}), \
                    patch("glare_video_timestamps.batch.run_video_process") as run:
                for options in cases:
                    with self.subTest(options=options), self.assertRaises(ValueError):
                        extract_inputs([root], output, provenance={"release_id": "test"}, **options)
                run.assert_not_called()
            self.assertFalse(output.exists())

    def test_cli_forwards_worker_count_and_expected_count_and_propagates_errors(self):
        """The coordinator's per-video failures make the CLI/Slurm job nonzero."""
        with patch("glare_video_timestamps.cli.extract_inputs", return_value={"errors": [{"error": "broken"}]}) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--input", "raw", "--output-folder", "out", "--workers", "4",
                                   "--expected-videos", "24"]), 1)
            self.assertEqual(run.call_args.kwargs["workers"], 4)
            self.assertEqual(run.call_args.kwargs["expected_videos"], 24)


if __name__ == "__main__":
    unittest.main()
