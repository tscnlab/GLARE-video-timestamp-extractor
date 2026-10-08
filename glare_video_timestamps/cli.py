"""Command-line interface for files, folders and release-verified exports."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .batch import extract_inputs
from .extraction import DEFAULT_MODEL, DEFAULT_ROI


def build_parser():
    """Expose input discovery, OCR precision, tests and integrity options."""
    parser = argparse.ArgumentParser(description="Extract the burned-in clock for every decoded video frame. No timestamp interpolation.")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="One or more video files or folders.")
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--recursive", action="store_true", help="Search folders recursively and preserve their relative structure.")
    parser.add_argument("--roi", type=int, nargs=4, default=DEFAULT_ROI,
                        metavar=("X", "Y", "WIDTH", "HEIGHT"),
                        help="Timestamp crop; default 238 2 220 36 includes the GLARE clock and fractional suffix.")
    parser.add_argument("--format", choices=("auto", "clock", "datetime"), default="auto", dest="timestamp_format")
    parser.add_argument("--fraction-digits", choices=("auto", "0", "1", "2", "3", "4", "5", "6"), default="auto",
                        help="Auto-detect display precision, or require the stated observed decimal digits. Never pads missing digits.")
    parser.add_argument("--scale", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-confidence", type=float, default=0.9)
    parser.add_argument("--device", default="cpu", help="Paddle execution device, e.g. cpu or gpu:0.")
    parser.add_argument("--model", default=DEFAULT_MODEL, dest="model_name")
    parser.add_argument("--model-dir", type=Path, help="Optional archived local recognition model directory.")
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--max-frames", type=int, help="Decode only this many initial frames per video (a bounded test).")
    limits.add_argument("--test-duration-seconds", type=float, help="Bounded test: convert nominal AVI seconds to a frame limit; not a wall-clock limit.")
    parser.add_argument("--overwrite", action="store_true")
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
            roi=tuple(args.roi), scale=args.scale, batch_size=args.batch_size,
            min_confidence=args.min_confidence, timestamp_format=args.timestamp_format,
            fraction_digits=digits, device=args.device, model_name=args.model_name,
            model_dir=args.model_dir, max_frames=args.max_frames,
            test_duration_seconds=args.test_duration_seconds,
            overwrite=args.overwrite, require_released_checkout=args.require_release,
            progress=not args.no_progress, progress_step=args.progress_step,
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 1 if result["errors"] else 0
