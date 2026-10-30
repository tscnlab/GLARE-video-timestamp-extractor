"""Command-line interface for files, folders and release-verified exports."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .batch import extract_inputs
from .extraction import DEFAULT_CPU_THREADS, DEFAULT_MODEL, DEFAULT_ROI
from .light import DEFAULT_LAMP_ROI, DEFAULT_MIN_EDGE, LightConfig


def build_parser():
    """Expose input discovery, OCR precision, tests and integrity options."""
    parser = argparse.ArgumentParser(description="Extract the burned-in clock for every decoded video frame. No timestamp interpolation.")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="One or more video files or folders.")
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--log-folder", type=Path, help="Internal logs; default: output-folder-logs, outside the published data.")
    parser.add_argument("--recursive", action="store_true", help="Search folders recursively and preserve their relative structure.")
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent independent CPU videos (default: 1). Each worker uses --cpu-threads native threads.")
    parser.add_argument("--expected-videos", type=int,
                        help="Refuse extraction if discovery does not find exactly this many videos.")
    parser.add_argument("--roi", type=int, nargs=4, default=DEFAULT_ROI,
                        metavar=("X", "Y", "WIDTH", "HEIGHT"),
                        help="Timestamp crop; default 238 2 220 36 includes the GLARE clock and fractional suffix.")
    parser.add_argument("--format", choices=("auto", "clock", "datetime"), default="auto", dest="timestamp_format")
    parser.add_argument("--fraction-digits", choices=("auto", "0", "1", "2", "3", "4", "5", "6"), default="auto",
                        help="Auto-detect display precision, or require the stated observed decimal digits. Never pads missing digits.")
    parser.add_argument("--scale", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=DEFAULT_CPU_THREADS,
                        help="Native CPU inference threads (default: 10); does not create Python workers.")
    parser.add_argument("--mkldnn", action=argparse.BooleanOptionalAction, default=False, dest="enable_mkldnn",
                        help="Request MKL-DNN acceleration if supported by the backend/platform (default: off).")
    parser.add_argument("--min-confidence", type=float, default=0.9)
    parser.add_argument("--device", default="cpu", help="Paddle execution device, e.g. cpu or gpu:0.")
    parser.add_argument("--model", default=DEFAULT_MODEL, dest="model_name")
    parser.add_argument("--model-dir", type=Path, help="Optional archived local recognition model directory.")
    parser.add_argument("--lamp-roi", type=int, nargs=4, default=DEFAULT_LAMP_ROI,
                        metavar=("X", "Y", "WIDTH", "HEIGHT"), help="Visible light-source crop; default 970 0 100 70.")
    parser.add_argument("--no-light-detection", action="store_true", help="Export timestamps only; useful when the source is not visible.")
    parser.add_argument("--lamp-channel", choices=("rgb", "red", "green", "blue", "gray"), default="rgb",
                        help="RGB tests channels separately to detect dim single-primary transitions.")
    parser.add_argument("--lamp-min-edge", type=float, default=DEFAULT_MIN_EDGE,
                        help="Minimum mean-channel edge in camera units (0–255; default: 5). Lower explicitly for especially dim signals.")
    parser.add_argument("--lamp-noise-multiplier", type=float, default=8.0, help="Channel threshold also exceeds this multiple of robust difference noise.")
    parser.add_argument("--lamp-confirmation-frames", type=int, default=3, help="Neighbouring frames used to confirm persistence; event stays on the original edge frame.")
    parser.add_argument("--lamp-min-off-frames", type=int, default=30, help="Post-offset guard against camera exposure recovery. Reduce for rapid pulses.")
    parser.add_argument("--lamp-dark-percentile", type=float, default=10.0, help="Percentile estimating dark-reference levels; assumes some dark frames.")
    parser.add_argument("--initial-light-state", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--lamp-edge-window-frames", type=int, default=8, help="Keep the strongest observed edge within this short local window; reduce for rapid colour/pulse sequences.")
    parser.add_argument("--test-start-frame", type=int, default=0,
                        help="Zero-based source frame where a bounded test starts (default: 0).")
    parser.add_argument("--test-duration-frames", type=int,
                        help="Frames to analyze from the test start; default: all remaining frames.")
    parser.add_argument("--require-release", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--progress-step", type=int, default=300)
    return parser


def main(arguments=None):
    """Run requested exports and return exit code 1 if any video failed."""
    parser = build_parser()
    args = parser.parse_args(arguments)
    digits = args.fraction_digits if args.fraction_digits == "auto" else int(args.fraction_digits)
    try:
        result = extract_inputs(
            args.input, args.output_folder, recursive=args.recursive,
            log_folder=args.log_folder, workers=args.workers, expected_videos=args.expected_videos,
            roi=tuple(args.roi), scale=args.scale, batch_size=args.batch_size,
            cpu_threads=args.cpu_threads, enable_mkldnn=args.enable_mkldnn,
            min_confidence=args.min_confidence, timestamp_format=args.timestamp_format,
            fraction_digits=digits, device=args.device, model_name=args.model_name,
            model_dir=args.model_dir, test_start_frame=args.test_start_frame,
            test_duration_frames=args.test_duration_frames,
            require_released_checkout=args.require_release,
            progress=not args.no_progress, progress_step=args.progress_step,
            lamp_roi=None if args.no_light_detection else tuple(args.lamp_roi),
            lamp_config=LightConfig(args.lamp_channel, args.lamp_min_edge,
                                    args.lamp_noise_multiplier, args.lamp_confirmation_frames,
                                    args.lamp_min_off_frames, args.lamp_dark_percentile, args.initial_light_state,
                                    args.lamp_edge_window_frames),
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 1 if result["errors"] else 0
