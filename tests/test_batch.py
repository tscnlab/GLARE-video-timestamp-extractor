"""Check folder layout, hidden inputs, output collisions and batch errors."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from glare_video_timestamps.batch import discover_videos, extract_inputs
from glare_video_timestamps.cli import build_parser, main
from glare_video_timestamps.light import LightConfig


class BatchTests(unittest.TestCase):
    """Verify predictable independent bundle destinations for arbitrary videos."""

    def test_nested_participants_preserved_and_hidden_files_ignored(self):
        """Nested folder structure survives discovery without Apple resource forks."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            source = root / "raw"
            participant = source / "300" / "session"
            participant.mkdir(parents=True)
            (participant / "recording.avi").touch()
            (participant / "._recording.avi").touch()
            output = root / "exports"
            jobs = discover_videos([source], output, recursive=True)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0][1], output.resolve() / "300" / "session")
            with self.assertRaisesRegex(ValueError, "No videos"):
                discover_videos([source], output)

    def test_same_stem_collision_is_rejected_before_processing(self):
        """Different containers cannot silently overwrite each other's export."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            (root / "same.avi").touch()
            (root / "same.mp4").touch()
            with self.assertRaisesRegex(ValueError, "Two videos"):
                discover_videos([root], root / "exports")

    def test_participant_layout_matches_for_root_folder_and_file_inputs(self):
        """All GLARE input selections must export directly into exports/300."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            raw = root / "raw"
            participant = raw / "300"
            participant.mkdir(parents=True)
            video = participant / "recording.avi"
            video.touch()
            output = root / "exports"
            for inputs, recursive in (([raw], True), ([participant], False), ([video], False)):
                jobs = discover_videos(inputs, output, recursive)
                self.assertEqual(jobs[0][1], output.resolve() / "300")

    def test_multiple_recordings_in_participant_are_not_overwritten(self):
        """Flattening a participant bundle must fail before colliding writes."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            participant = root / "300"
            participant.mkdir()
            (participant / "one.avi").touch()
            (participant / "two.avi").touch()
            with self.assertRaisesRegex(ValueError, "Each participant/session"):
                discover_videos([participant], root / "exports")

    def test_output_subtree_is_excluded(self):
        """Placing exports under a raw tree never reimports exported videos."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            (root / "raw.avi").touch()
            output = root / "exports"
            output.mkdir()
            (output / "generated.avi").touch()
            self.assertEqual(len(discover_videos([root], output, recursive=True)), 1)

    def test_batch_keeps_success_when_another_video_fails(self):
        """Per-video errors are retained without discarding successful outputs."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            (root / "a.avi").touch()
            (root / "b.avi").touch()
            with patch("glare_video_timestamps.batch.extract_video", side_effect=[
                {"decoded_frame_count": 3, "reused": False}, ValueError("broken video")
            ]):
                result = extract_inputs([root], root / "exports",
                                        provenance={"release_id": "test"})
            self.assertEqual(len(result["exports"]), 1)
            self.assertEqual(len(result["errors"]), 1)
            self.assertTrue((root / "exports" / "batch_summary.json").is_file())
            self.assertGreaterEqual(result["exports"][0]["wall_seconds"], 0)
            self.assertGreater(result["exports"][0]["frames_per_second"], 0)
            self.assertEqual(result["performance"]["fresh_frame_count"], 3)

    def test_reused_export_is_not_an_extraction_benchmark(self):
        """Cached frame counts must not inflate fresh extraction throughput."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            (root / "a.avi").touch()
            with patch("glare_video_timestamps.batch.extract_video", return_value={
                "decoded_frame_count": 1000, "reused": True
            }):
                result = extract_inputs([root], root / "exports", provenance={"release_id": "test"})
            self.assertIsNone(result["exports"][0]["frames_per_second"])
            self.assertEqual(result["performance"]["fresh_frame_count"], 0)
            self.assertEqual(result["performance"]["reused_export_count"], 1)

    def test_cli_explicit_precision_and_input_selection(self):
        """The CLI exposes observed precision rather than a target interpolation rate."""
        args = build_parser().parse_args(["--input", "a.avi", "b.mp4", "--output-folder", "out",
                                          "--fraction-digits", "3", "--test-duration-frames", "30",
                                          "--test-start-frame", "120"])
        self.assertEqual(args.fraction_digits, "3")
        self.assertEqual(len(args.input), 2)
        self.assertEqual(args.test_duration_frames, 30)
        self.assertEqual(args.test_start_frame, 120)

    def test_cli_has_no_legacy_migration_mode(self):
        """Removed migration flags fail clearly instead of altering old exports."""
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                build_parser().parse_args([
                    "--input", "a.avi", "--output-folder", "out", "--light-events-only"
                ])
        self.assertEqual(error.exception.code, 2)

    def test_cli_lamp_sensitivity_matches_api_and_accepts_override(self):
        """CLI and API share the safer default while retaining explicit sensitivity."""
        arguments = ["--input", "a.avi", "--output-folder", "out"]
        defaults = build_parser().parse_args(arguments)
        self.assertEqual(defaults.lamp_min_edge, 5)
        self.assertEqual(defaults.lamp_min_edge, LightConfig().min_edge)
        sensitive = build_parser().parse_args(arguments + ["--lamp-min-edge", "2"])
        self.assertEqual(sensitive.lamp_min_edge, 2)

    def test_cli_cpu_controls_defaults_and_forwarding(self):
        """CPU controls preserve defaults and reach the batch API explicitly."""
        arguments = ["--input", "a.avi", "--output-folder", "out"]
        defaults = build_parser().parse_args(arguments)
        self.assertEqual(defaults.cpu_threads, 10)
        self.assertFalse(defaults.enable_mkldnn)
        self.assertFalse(build_parser().parse_args(arguments + ["--mkldnn", "--no-mkldnn"]).enable_mkldnn)
        with patch("glare_video_timestamps.cli.extract_inputs", return_value={"errors": []}) as extract, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(arguments + ["--cpu-threads", "4", "--mkldnn"]), 0)
        self.assertEqual(extract.call_args.kwargs["cpu_threads"], 4)
        self.assertTrue(extract.call_args.kwargs["enable_mkldnn"])

    def test_shared_model_receives_cpu_settings_once(self):
        """Batch reuse does not lose settings or create one model per video."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            (root / "a.avi").touch()
            (root / "b.avi").touch()

            def fake_extract(video, destination, **options):
                """Exercise the lazy shared provider without running neural OCR."""
                options["recognizer_provider"]()
                return {"decoded_frame_count": 3, "reused": False}

            with patch("glare_video_timestamps.batch.create_recognizer") as factory, \
                    patch("glare_video_timestamps.batch.extract_video", side_effect=fake_extract):
                result = extract_inputs([root], root / "exports", cpu_threads=2,
                                        enable_mkldnn=True, provenance={"release_id": "test"})
            factory.assert_called_once()
            self.assertEqual(factory.call_args.kwargs, {"cpu_threads": 2, "enable_mkldnn": True})
            self.assertFalse(result["exports"][0]["model_already_loaded"])
            self.assertTrue(result["exports"][1]["model_already_loaded"])


if __name__ == "__main__":
    unittest.main()
