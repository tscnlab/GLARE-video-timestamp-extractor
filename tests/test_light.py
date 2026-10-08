"""Check physical source edges, coloured primaries and exact timestamp joins."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from glare_video_timestamps.extraction import CSV_FIELDS, extract_video
from glare_video_timestamps.provenance import sha256_file
from glare_video_timestamps.light import LightConfig, detect_light_transitions
from test_extraction import Recognizer, Result, make_video


def lamp_array(rgb):
    """Append a standard weighted gray mean to known RGB measurement fixtures."""
    rgb = np.asarray(rgb, dtype=float)
    return np.column_stack([rgb, rgb @ np.array([.299, .587, .114])])


class DetectionTests(unittest.TestCase):
    """Isolate detector invariants from OCR and camera codecs."""

    def test_white_lamp_transition_frames_are_not_shifted_by_confirmation(self):
        """Persistence verification must leave the event on the original step."""
        levels = np.full((100, 3), 20.)
        levels[20:70] += 130
        states, events, qc = detect_light_transitions(lamp_array(levels))
        self.assertEqual([(row["transition"], row["frame_index"]) for row in events],
                         [("lights_on", 20), ("lights_off", 70)])
        self.assertEqual(states[19], "OFF")
        self.assertEqual(states[20], "ON")
        self.assertEqual(states[70], "OFF")
        self.assertEqual(qc["on_count"], 1)

    def test_dim_single_primary_edges_work_for_each_colour(self):
        """A small blue/red step must not disappear under luminance weighting."""
        for channel in range(3):
            levels = np.full((80, 3), 20.)
            levels[20:50, channel] += 3
            _, events, _ = detect_light_transitions(lamp_array(levels))
            self.assertEqual([row["frame_index"] for row in events], [20, 50])
        _, gray_events, _ = detect_light_transitions(
            lamp_array(levels), LightConfig(channel="gray")
        )
        self.assertEqual(gray_events, [])

    def test_small_precursor_cannot_borrow_confirmation_from_main_edge(self):
        """Offset must stay on the large dark step, not a preceding ramp fluctuation."""
        levels = np.full((100, 3), 20.)
        levels[20:70] += 130
        levels[69] -= 3
        _, events, _ = detect_light_transitions(lamp_array(levels))
        self.assertEqual([row["frame_index"] for row in events], [20, 70])

    def test_initial_dark_exposure_drift_does_not_hide_first_onset(self):
        """A bright early dark background must not be classified as an active lamp."""
        levels = np.full((160, 3), 60.)
        levels[:60] = 100
        levels[30:60] = 200
        levels[60:100] = 60
        levels[100:130] = 190
        _, events, qc = detect_light_transitions(lamp_array(levels))
        self.assertEqual(qc["initial_state"], "OFF")
        self.assertEqual([row["frame_index"] for row in events], [30, 60, 100, 130])

    def test_colour_change_while_emitting_is_not_an_off_on_cycle(self):
        """Red→green→blue continuously lit switches preserve one light cycle."""
        levels = np.full((120, 3), 20.)
        levels[20:45, 0] += 5
        levels[45:70, 1] += 5
        levels[70:95, 2] += 5
        _, events, _ = detect_light_transitions(lamp_array(levels))
        self.assertEqual([row["frame_index"] for row in events], [20, 95])

    def test_one_frame_flash_or_codec_spike_is_not_confirmed(self):
        """A single spurious high frame must not generate a source interval."""
        levels = np.full((80, 3), 20.)
        levels[30] += 130
        _, events, qc = detect_light_transitions(lamp_array(levels))
        self.assertEqual(events, [])
        self.assertGreater(qc["rejected_edge_candidates"], 0)

    def test_camera_exposure_recovery_after_off_does_not_add_on_event(self):
        """The post-off guard suppresses a fast rebound in an otherwise dark ROI."""
        levels = np.full((100, 3), 20.)
        levels[20:60] += 130
        levels[60:65] = 10
        levels[65:] = 23
        _, events, _ = detect_light_transitions(lamp_array(levels))
        self.assertEqual([row["frame_index"] for row in events], [20, 60])

    def test_initial_on_video_does_not_fabricate_frame_zero_onset(self):
        """An observed offset can be retained with an explicitly unpaired cycle."""
        levels = np.full((80, 3), 20.)
        levels[:40] += 100
        _, events, qc = detect_light_transitions(lamp_array(levels))
        self.assertEqual([row["transition"] for row in events], ["lights_off"])
        self.assertEqual(events[0]["quality_status"], "unpaired_offset")
        self.assertEqual(qc["initial_state"], "ON")

    def test_short_recording_with_no_edges_keeps_every_state(self):
        """A dark test clip has no invented transition timestamps."""
        states, events, qc = detect_light_transitions(lamp_array([[20, 20, 20]]))
        self.assertEqual(len(states), 1)
        self.assertEqual(events, [])
        self.assertEqual(qc["on_count"], 0)


class LightExportTests(unittest.TestCase):
    """Join physical edges to exact same-frame OCR readings in a real encoded video."""

    def test_dim_encoded_lamp_events_and_missing_clock_are_retained(self):
        """Pixel evidence survives missing OCR; event times are never filled."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            video_path = root / "dim_blue.avi"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 80))
            self.assertTrue(writer.isOpened())
            try:
                for frame_index in range(60):
                    frame = np.full((80, 640, 3), 20, dtype=np.uint8)
                    if 15 <= frame_index < 40:
                        frame[45:70, 20:50, 0] = 32
                    writer.write(frame)
            finally:
                writer.release()
            readings = [Result("10:33:28")] * 60
            readings[15] = Result("bad OCR")
            readings[40] = Result("10:33:29")
            output = root / "export"
            manifest = extract_video(video_path, output, lamp_roi=(20, 45, 30, 25),
                                     lamp_config=LightConfig(min_off_frames=2),
                                     recognizer_provider=lambda: Recognizer(readings),
                                     provenance={"release_id": "test"}, progress=False)
            with (output / "frame_timestamps.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            with (output / "light_transitions.csv").open() as handle:
                events = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 60)
            self.assertEqual([row["frame_index"] for row in events], ["15", "40"])
            self.assertEqual(events[0]["timestamp"], "")
            self.assertIn("no_timestamp", events[0]["quality_status"])
            self.assertEqual(events[1]["timestamp"], "10:33:29")
            self.assertEqual(events[1]["timestamp_precision_s"], "1")
            self.assertEqual(rows[15]["lights_on"], "1")
            self.assertEqual(rows[40]["lights_off"], "1")
            self.assertEqual(rows[39]["light_state"], "ON")
            self.assertIn("light_transitions.csv", manifest["output_hashes"])

    def test_legacy_timestamp_bundle_can_gain_lights_without_repeating_ocr(self):
        """A version-0.1 bundle retains exact clocks and its original source identity."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            video = root / "source.avi"
            output = root / "export"
            make_video(video)
            old = extract_video(video, output, lamp_roi=None,
                                recognizer_provider=lambda: Recognizer([Result("10:33:28")] * 4),
                                provenance={"version": "0.1.0", "release_id": "v0.1.0"}, progress=False)
            with (output / "frame_timestamps.csv").open() as handle:
                original_rows = [{key: row[key] for key in CSV_FIELDS} for row in csv.DictReader(handle)]
            # Construct the real older schema: timestamp-only CSV and two
            # artifact hashes. Augmentation must not depend on new columns.
            with (output / "frame_timestamps.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
                writer.writeheader()
                writer.writerows(original_rows)
            old["export_schema_version"] = "1.0.0"
            old["extractor_version"] = "0.1.0"
            old["output_hashes"] = {name: sha256_file(output / name) for name in ("frame_timestamps.csv", "qc.json")}
            (output / "manifest.json").write_text(json.dumps(old))
            (output / "light_transitions.csv").unlink()
            provider = Mock(side_effect=RuntimeError("OCR must not be loaded"))
            new_release = {"version": "0.2.0", "release_id": "v0.2.0"}
            updated = extract_video(video, output, light_events_only=True,
                                    lamp_roi=(20, 45, 30, 25), recognizer_provider=provider,
                                    provenance=new_release, progress=False)
            provider.assert_not_called()
            self.assertEqual(updated["timestamp_origin"]["extractor_release"]["release_id"], "v0.1.0")
            with (output / "frame_timestamps.csv").open() as handle:
                updated_rows = [{key: row[key] for key in CSV_FIELDS} for row in csv.DictReader(handle)]
            self.assertEqual(updated_rows, original_rows)
            reused = extract_video(video, output, light_events_only=True,
                                   lamp_roi=(20, 45, 30, 25), recognizer_provider=provider,
                                   provenance=new_release, progress=False)
            self.assertTrue(reused["reused"])


if __name__ == "__main__":
    unittest.main()
