"""Check folder layout, hidden inputs, output collisions and batch errors."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from glare_video_timestamps.batch import discover_videos, extract_inputs
from glare_video_timestamps.cli import build_parser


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
            self.assertEqual(jobs[0][1], output.resolve() / "300" / "session" / "recording")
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

    def test_cli_explicit_precision_and_input_selection(self):
        """The CLI exposes observed precision rather than a target interpolation rate."""
        args = build_parser().parse_args(["--input", "a.avi", "b.mp4", "--output-folder", "out",
                                          "--fraction-digits", "3", "--max-frames", "30"])
        self.assertEqual(args.fraction_digits, "3")
        self.assertEqual(len(args.input), 2)
        self.assertEqual(args.max_frames, 30)


if __name__ == "__main__":
    unittest.main()
