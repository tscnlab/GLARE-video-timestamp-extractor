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

    def test_production_launch_is_full_cohort_with_bounded_accelerated_workers(self):
        """The normal job uses the validated settings, not a test window/reference run."""
        (self.root / "fixture.sif").touch()
        (self.root / "run.sh").symlink_to(PROJECT_ROOT / "run.sh")
        environment = {**self.environment, "SLURM_CPUS_PER_TASK": "32", "OUTPUT_ROOT": str(self.root / "fresh-output")}
        result = subprocess.run(["bash", str(PROJECT_ROOT / "run.sh")],
                                cwd=self.root, env=environment, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(self.arguments_file.read_text())
        for flag, value in (("--input", "/data"), ("--workers", "4"), ("--cpu-threads", "8"),
                            ("--batch-size", "128"), ("--expected-videos", "24"),
                            ("--output-folder", "/exports")):
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertIn("--mkldnn", args)
        # Replay the recorded command through a stub, including paths with spaces.
        recorded = (self.root / "logs/timestamps-123/command.txt").read_text()
        replay = subprocess.run(["bash", "-c", 'sbatch() { printf "<%s>\n" "$@"; }; ' + recorded],
                                capture_output=True, text=True, check=True)
        self.assertEqual(replay.stdout.splitlines(), ["<run.sh>"])
        self.assertNotIn("--test-start-frame", args)
        self.assertNotIn("--test-duration-frames", args)
        self.assertNotIn("--overwrite", args)
        self.assertFalse(any(arg.startswith("--cpu-bind") for arg in args))



    def test_missing_input_or_image_reports_path_before_creating_outputs(self):
        """Early path failures must explain empty jobs without touching export folders."""
        script = Path(__file__).resolve().parents[1] / "run.sh"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = {**os.environ, "DATA_ROOT": str(root / "missing-data"),
                           "OUTPUT_ROOT": str(root / "out"), "CONTAINER_IMAGE": str(root / "missing.sif"),
                           "SLURM_JOB_ID": "test", "SLURM_CPUS_PER_TASK": "32"}
            result = subprocess.run(["bash", str(script)], cwd=root, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(environment["DATA_ROOT"], result.stderr)
            self.assertIn("Input directory", result.stderr)
            self.assertFalse((root / "out").exists())
            (root / "missing-data").mkdir()
            result = subprocess.run(["bash", str(script)], cwd=root, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(environment["CONTAINER_IMAGE"], result.stderr)
            self.assertIn("Container image", result.stderr)
            self.assertFalse((root / "out").exists())



if __name__ == "__main__":
    unittest.main()
