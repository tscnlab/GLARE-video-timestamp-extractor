"""Exercise submission-script argument routing without Slurm or a container."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from glare_video_timestamps.provenance import PROJECT_ROOT


@unittest.skipUnless(shutil.which("bash"), "Submission-script checks require Bash")
class SubmissionTests(unittest.TestCase):
    """Keep Nyx's unbound default explicit while preserving checked bound mode."""

    def setUp(self):
        """Create fake srun/hash tools; no real jobs or containers are launched."""
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.arguments_file = self.root / "arguments.json"
        stub_srun = self.root / "srun"
        stub_srun.write_text(
            f"#!{sys.executable}\nimport json, os, sys\n"
            "from pathlib import Path\n"
            "Path(os.environ['GLARE_TEST_ARGUMENTS']).write_text(json.dumps(sys.argv[1:]))\n")
        stub_hash = self.root / "sha256sum"
        stub_hash.write_text(f"#!{sys.executable}\nprint('a' * 64 + '  fixture.sif')\n")
        for tool in (stub_srun, stub_hash):
            tool.chmod(0o755)
        self.environment = {**os.environ, "PATH": str(self.root) + os.pathsep + os.environ.get("PATH", ""),
                            "DATA_ROOT": str(self.root), "CONTAINER_IMAGE": "fixture.sif",
                            "SLURM_CPUS_PER_TASK": "10", "SLURM_JOB_ID": "123",
                            "GLARE_TEST_ARGUMENTS": str(self.arguments_file)}
        self.environment.pop("BENCHMARK_PLACEMENT", None)

    def tearDown(self):
        """Remove only test-owned launch stubs and captured arguments."""
        self.temp.cleanup()

    def launch(self):
        """Run the real script body with fake executables and return its result."""
        return subprocess.run(["bash", str(PROJECT_ROOT / "run_cpu_benchmark.sh"),
                               "--sweep", "batch-size", "--cpu-threads", "8"],
                              cwd=self.root, env=self.environment, capture_output=True, text=True, check=False)

    def test_default_unbound_launch_keeps_cpu_budget_but_no_binding_guard(self):
        """Nyx's normal command must not request unsupported binding or reject its mask."""
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = json.loads(self.arguments_file.read_text())
        self.assertIn("--exact", arguments)
        self.assertIn("--ntasks=1", arguments)
        self.assertIn("--cpus-per-task=10", arguments)
        self.assertIn("--unbound-screening", arguments)
        self.assertNotIn("--max-affinity-cpus", arguments)
        self.assertFalse(any(value.startswith(("--cpu-bind", "--threads-per-core")) for value in arguments))
        self.assertEqual(arguments[-4:], ["--sweep", "batch-size", "--cpu-threads", "8"])

    def test_bound_launch_still_requests_binding_and_strict_preflight(self):
        """Supported clusters can explicitly retain the previous guarded mode."""
        self.environment["BENCHMARK_PLACEMENT"] = "bound"
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = json.loads(self.arguments_file.read_text())
        self.assertIn("--cpu-bind=verbose,threads", arguments)
        self.assertIn("--threads-per-core=1", arguments)
        self.assertNotIn("--unbound-screening", arguments)
        self.assertEqual(arguments[arguments.index("--max-affinity-cpus") + 1], "10")

    def test_unknown_mode_does_not_launch_srun(self):
        """A typo cannot silently fall back to an uncontrolled placement policy."""
        self.environment["BENCHMARK_PLACEMENT"] = "typo"
        result = self.launch()
        self.assertEqual(result.returncode, 2)
        self.assertIn("BENCHMARK_PLACEMENT must be", result.stderr)
        self.assertFalse(self.arguments_file.exists())

    def test_production_launch_is_full_cohort_with_bounded_accelerated_workers(self):
        """The normal job uses the validated settings, not a test window/reference run."""
        environment = {**self.environment, "SLURM_CPUS_PER_TASK": "32"}
        result = subprocess.run(["bash", str(PROJECT_ROOT / "run.sh")],
                                cwd=self.root, env=environment, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(self.arguments_file.read_text())
        for flag, value in (("--input", "/data"), ("--workers", "4"), ("--cpu-threads", "8"),
                            ("--batch-size", "128"), ("--expected-videos", "24"),
                            ("--output-folder", "/workspace/exports/full-cohort")):
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertIn("--mkldnn", args)
        self.assertNotIn("--test-start-frame", args)
        self.assertNotIn("--test-duration-frames", args)
        self.assertNotIn("--overwrite", args)
        self.assertFalse(any(arg.startswith("--cpu-bind") for arg in args))

    def test_full_validation_runs_two_unbounded_trials_and_preserves_review_exit(self):
        """Exercise the embedded driver without launching Slurm, OCR or a container."""
        stub = self.root / "srun"
        stub.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\nfrom pathlib import Path\nfrom unittest.mock import patch\n"
            f"sys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
            "root = Path(os.environ['DATA_ROOT'])\n"
            "source = sys.stdin.read()\n"
            "sys.argv = ['validation', str(root / os.environ['GLARE_TEST_CASE'])]\n"
            "calls = []\n"
            "def fake_trial(arguments, folder, settings, inherit):\n"
            "    calls.append({'arguments': arguments, 'settings': settings, 'inherit': inherit})\n"
            "    return folder / 'exports/300', {'extraction_wall_seconds': 1, 'mkldnn_effective': settings['enable_mkldnn']}\n"
            "with patch('glare_video_timestamps.benchmark.run_trial', side_effect=fake_trial), "
            "patch('glare_video_timestamps.comparison.compare_bundles', "
            "return_value={'status': os.environ['GLARE_TEST_CASE']}):\n"
            "    try:\n"
            "        exec(compile(source, '<validation>', 'exec'))\n"
            "    finally:\n"
            "        Path(os.environ['GLARE_TEST_ARGUMENTS']).write_text(json.dumps(calls))\n")
        for status, expected_code in (("identical", 0), ("confidence_only", 1)):
            with self.subTest(status=status):
                environment = {**self.environment, "GLARE_TEST_CASE": status}
                result = subprocess.run(["bash", str(PROJECT_ROOT / "run_cpu_validation.sh")],
                                        cwd=self.root, env=environment, capture_output=True,
                                        text=True, check=False)
                self.assertEqual(result.returncode, expected_code, result.stderr)
                calls = json.loads(self.arguments_file.read_text())
                self.assertEqual(len(calls), 2)
                self.assertEqual([call['settings'] for call in calls], [
                    {"cpu_threads": 10, "batch_size": 32, "enable_mkldnn": False},
                    {"cpu_threads": 8, "batch_size": 128, "enable_mkldnn": True}])
                for call in calls:
                    self.assertEqual(call['arguments'], ["--input", "/data/300", "--recursive"])
                    self.assertFalse(call['inherit'])
                report = json.loads((self.root / status / "validation_summary.json").read_text())
                self.assertTrue(report['complete'])
                self.assertTrue(report['mkldnn_confirmed'])
                self.assertEqual(report['comparison']['status'], status)


if __name__ == "__main__":
    unittest.main()
