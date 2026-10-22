"""Detect visible lamp on/off edges in white or coloured video recordings.

The detector measures changes in a directly visible source ROI, following the
frame-difference approach of the GLARE-W light-duration audit. RGB channels are
kept separate so a dim blue/red primary is not weakened by grayscale weighting.
This is camera evidence, not a physical lux or zero-output measurement.
"""

from dataclasses import asdict, dataclass

import numpy as np


DEFAULT_LAMP_ROI = (970, 0, 100, 70)
# Participant-300 QC found persistent dark-adaptation edges near 2.5 units.
# Five rejects that event without shifting any of its 60 true stimulus edges;
# especially dim recordings can still opt into a lower minimum explicitly.
DEFAULT_MIN_EDGE = 5.0
MEASUREMENT_FIELDS = ["lamp_red_mean", "lamp_green_mean", "lamp_blue_mean", "lamp_gray_mean"]
EVENT_FIELDS = ["transition_id", "cycle_id", "transition", "frame_index", "previous_frame_index",
                "timestamp", "timestamp_kind", "fraction_digits", "timestamp_precision_s",
                "clock_seconds", "ocr_confidence", "timestamp_status", "edge_channel",
                "edge_change", "edge_threshold", "quality_status"]


@dataclass(frozen=True)
class LightConfig:
    """Explicit camera-edge parameters; all windows are counts of actual frames."""

    channel: str = "rgb"
    min_edge: float = DEFAULT_MIN_EDGE
    noise_multiplier: float = 8.0
    confirmation_frames: int = 3
    min_off_frames: int = 30
    dark_percentile: float = 10.0
    initial_state: str = "auto"
    edge_window_frames: int = 8

    def validate(self):
        """Reject invalid sensitivity/state parameters before decoding."""
        if self.channel not in {"rgb", "red", "green", "blue", "gray"}:
            raise ValueError("lamp channel must be rgb, red, green, blue or gray")
        if not np.isfinite(self.min_edge) or self.min_edge <= 0:
            raise ValueError("lamp min-edge must be positive and finite")
        if not np.isfinite(self.noise_multiplier) or self.noise_multiplier <= 0:
            raise ValueError("lamp noise-multiplier must be positive and finite")
        if self.confirmation_frames < 1 or self.min_off_frames < 0:
            raise ValueError("Lamp confirmation frames must be >=1 and minimum off frames >=0")
        if self.edge_window_frames < 1:
            raise ValueError("Lamp edge-window frames must be >=1")
        if not 0 <= self.dark_percentile <= 50:
            raise ValueError("Lamp dark-percentile must be within [0, 50]")
        if self.initial_state not in {"auto", "on", "off"}:
            raise ValueError("Initial light state must be auto, on or off")

    def to_dict(self):
        """Return JSON-compatible settings for export provenance/cache matching."""
        return asdict(self)


def measure_lamp(frame, roi):
    """Return raw mean RGB/gray values for one source crop without temporal filtering."""
    import cv2
    x, y, width, height = roi
    crop = frame[y:y + height, x:x + width]
    if crop.shape[:2] != (height, width):
        raise ValueError(f"Lamp ROI {roi} exceeds decoded frame shape {frame.shape}")
    blue, green, red = np.mean(crop, axis=(0, 1))
    gray = float(np.mean(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)))
    return dict(zip(MEASUREMENT_FIELDS, (float(red), float(green), float(blue), gray)))


def infer_initial_state(levels, differences, thresholds, window):
    """Return initial ON/OFF as bool, or None without a major persistent edge.

    Inputs are selected-channel levels/differences, per-channel noise thresholds
    and the confirmation-window length. Compare neighbouring-window medians,
    not individual frame jumps: a real onset can span multiple frames while a
    later offset happens in one. The first major persistent change establishes
    direction; absolute brightness alone cannot establish emitted light.
    """
    changes = []
    candidates = np.flatnonzero(np.any(np.abs(differences) >= thresholds, axis=1))
    for index in candidates:
        if index == 0 or index + window > len(levels):
            continue
        before = np.median(levels[max(0, index - window):index], axis=0)
        after = np.median(levels[index:index + window], axis=0)
        change = after - before
        if np.any(np.abs(change) >= thresholds):
            changes.append(change)
    if not changes:
        return None
    changes = np.asarray(changes)
    major = np.maximum(thresholds, float(np.max(np.abs(changes))) * 0.5)
    for change in changes:
        important = np.abs(change) >= major
        if np.any(important):
            channel = int(np.argmax(np.abs(change) * important))
            return bool(change[channel] < 0)
    return None


def detect_light_transitions(measurements, config=LightConfig()):
    """Return per-frame source states, confirmed physical edges and detector QC.

    Candidates are one-frame changes, not interpolated crossing times. A robust
    channel-specific MAD of differences sets the noise threshold above a chosen
    minimum. Medians of neighbouring frame windows confirm persistence while
    the event remains on the original change frame. An off edge must return all
    selected channels to the local pre-on dark level, so a red→green switch
    during continuous illumination is not labelled off. A brief post-off guard
    suppresses automatic-exposure recovery; it is configurable for rapid pulses.

    Automatic dark/initial-state estimates assume the video contains some dark
    frames. They cannot establish calibrated zero light or distinguish a change
    in room/camera lighting from the selected source. Raw measurements and all
    effective thresholds are exported for inspection.
    """
    config.validate()
    values = np.asarray(measurements, dtype=float)
    if values.ndim != 2 or values.shape[1] != 4 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Lamp measurements must be a finite N×4 array of RGB/gray means")
    channels = ["red", "green", "blue"] if config.channel == "rgb" else [config.channel]
    indices = [MEASUREMENT_FIELDS.index(f"lamp_{channel}_mean") for channel in channels]
    levels = values[:, indices]
    differences = np.diff(levels, axis=0, prepend=levels[:1])
    medians = np.median(differences, axis=0)
    noise = 1.4826 * np.median(np.abs(differences - medians), axis=0)
    thresholds = np.maximum(config.min_edge, config.noise_multiplier * noise)
    dark_reference = np.percentile(levels, config.dark_percentile, axis=0)
    window = config.confirmation_frames
    # Exposure can make the dark source brighter early than late in a video.
    # Infer startup state from the direction of the first major persistent edge
    # rather than declaring a high initial background to be emitted light.
    initial_on = infer_initial_state(levels, differences, thresholds, window)
    is_on = bool(initial_on) if config.initial_state == "auto" else config.initial_state == "on"
    states = np.full(len(levels), "ON" if is_on else "OFF", dtype=object)
    dark_before_on = dark_reference.copy()
    last_off = None
    cycle = 0
    active_cycle = None
    events = []
    rejected = 0
    for frame_index in range(1, len(levels)):
        delta = differences[frame_index]
        direction = -1 if is_on else 1
        score = direction * delta / thresholds
        if np.max(score) < 1:
            states[frame_index] = "ON" if is_on else "OFF"
            continue
        # A small precursor followed immediately by the much larger physical
        # edge must not borrow its confirmation window and get timestamped an
        # earlier frame. Retain the strongest observed edge in that window.
        future_scores = direction * differences[frame_index:min(frame_index + config.edge_window_frames, len(levels))] / thresholds
        if np.max(future_scores) > np.max(score):
            rejected += 1
            states[frame_index] = "ON" if is_on else "OFF"
            continue
        if frame_index + window > len(levels):
            rejected += 1
            states[frame_index] = "ON" if is_on else "OFF"
            continue
        before = np.median(levels[max(0, frame_index - window):frame_index], axis=0)
        after = np.median(levels[frame_index:frame_index + window], axis=0)
        confirmed = bool(np.any(direction * (after - before) >= thresholds))
        if is_on:
            confirmed = confirmed and bool(np.all(after <= dark_before_on + thresholds))
        else:
            confirmed = confirmed and bool(np.any(after > dark_reference + thresholds))
            confirmed = confirmed and (last_off is None or frame_index - last_off >= config.min_off_frames)
        if confirmed:
            channel_index = int(np.argmax(score))
            if is_on:
                transition = "lights_off"
                is_on = False
                last_off = frame_index
            else:
                transition = "lights_on"
                is_on = True
                cycle += 1
                active_cycle = cycle
                dark_before_on = before.copy()
            events.append({"transition_id": len(events) + 1,
                           "cycle_id": active_cycle if active_cycle is not None else "",
                           "transition": transition, "frame_index": frame_index,
                           "previous_frame_index": frame_index - 1,
                           "edge_channel": channels[channel_index],
                           "edge_change": float(delta[channel_index]),
                           "edge_threshold": float(thresholds[channel_index]),
                           "quality_status": "confirmed" if active_cycle is not None else "unpaired_offset"})
            if transition == "lights_off":
                active_cycle = None
        else:
            rejected += 1
        states[frame_index] = "ON" if is_on else "OFF"
    warnings = []
    if not events:
        warnings.append("No confirmed source transitions; a dark control or steady source is possible.")
        if initial_on is None and config.initial_state == "auto":
            states[:] = "UNKNOWN"
    if initial_on and config.initial_state == "auto":
        warnings.append("Video appears to start with the source on; no unseen onset is fabricated.")
    if is_on:
        warnings.append("Video ends with the source on; the last cycle has no observed offset.")
    qc = {"enabled": True, "parameters": config.to_dict(),
          "channel_thresholds": dict(zip(channels, map(float, thresholds))),
          "channel_noise_mad": dict(zip(channels, map(float, noise))),
          "estimated_dark_reference": dict(zip(channels, map(float, dark_reference))),
          "initial_state": str(states[0]), "final_state": str(states[-1]),
          "on_count": sum(row["transition"] == "lights_on" for row in events),
          "off_count": sum(row["transition"] == "lights_off" for row in events),
          "unpaired_offset_count": sum(row["quality_status"] == "unpaired_offset" for row in events),
          "rejected_edge_candidates": rejected, "warnings": warnings,
          "method": "Consecutive-frame source ROI changes with RGB noise thresholds and persistence confirmation",
          "timing_policy": "Event frame is observed; its timestamp is copied from OCR at that frame, never interpolated"}
    return states, events, qc
