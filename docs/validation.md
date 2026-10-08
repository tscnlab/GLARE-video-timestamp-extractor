# Initial validation

Validation date: 8 October 2026. These were bounded tests, not full participant
exports. Production exports should be generated from the tagged release with
`--require-release`, retaining CSV, QC and manifest together.

## Real-video checks

The new repository's own `uv.lock` environment was installed and used: Python
3.13.0, NumPy 2.3.5, OpenCV-contrib 4.10.0.84, PaddleOCR 3.7.0, PaddlePaddle
3.3.1 and PaddleX 3.7.2. Recognition used the CPU `PP-OCRv6_medium_rec` model,
threefold crop enlargement, batch size 32 and minimum confidence 0.9.

| Input | Crop (x y width height) | Decoded/accepted frames | Detected precision | First → last reading |
|---|---|---|---|---|
| GLARE-W participant 300 `01_data_video_recording_20250204T144824.avi` | 238 2 220 36 | 90/90 | 1 second (0 fraction digits) | 14:49:31 → 14:49:34 |
| Validation participant 55 `facial_recording.mp4` | 238 2 220 36 | 90/90 | 1 millisecond (3 fraction digits) | 10:33:28.698 → 10:33:31.810 |
| Same participant-55 file, full date/clock | 2 2 456 36 | 30/30 | Dated, 1 millisecond | 2026-08-18T10:33:28.698 → 2026-08-18T10:33:29.725 |

Every frame index was present in decoder order. All accepted clock-only readings
were identical to their original OCR text; no interpolation or fraction padding
was performed. The GLARE-W CSV retained repeated whole seconds as expected.
The dated output only standardized the date/time separator to ISO `T`.

The locally cached model artifact hashes were:

| File | SHA-256 |
|---|---|
| `inference.json` | `0b2e25e990bd072f1bf77d59d67d508bce6c4bd44af6624e0fb27d6da2cd00e8` |
| `inference.pdiparams` | `1b01c79a914587933f615569e75de54f2e638ebb5d3f3b3c1b38c24ede8c7319` |
| `inference.yml` | `991b700facf5b50a7de193468207d5f4255b538dde0d312ae3b7c7a9b6873129` |

These checks establish support for the supplied display formats, not OCR
accuracy for every frame of every recording. Full exports retain QC and raw
OCR evidence so downstream analyses can review gaps and anomalies.

## Automated checks

Twenty unit/integration tests passed. The tests use tiny real encoded videos
with deterministic OCR substitutes to isolate decoding/output invariants, plus
isolated Git repositories for source/version checks. They verify:

- whole seconds never acquire decimal digits;
- fractional digits/trailing zeros and valid dates are preserved;
- malformed clocks, invalid dates, partial readings and low confidence remain gaps;
- missing millisecond suffixes are rejected rather than padded;
- one output row per decoded frame and clear bounded-test scope;
- midnight rollover and backward readings remain auditable;
- tampered exports and conflicting input/settings cannot silently reuse outputs;
- failed overwrites leave a previous complete export untouched;
- hidden files, nested participants, output subtrees and filename collisions;
- clean tagged lockfile-backed releases and dirty-checkout rejection.

Run the tests with `uv run --locked python -m unittest discover -s tests -v`.

## Light-transition validation (0.2.0)

The entire local participant-55 validation video (12,302 frames) was decoded
for lamp measurements without additional OCR. All 10 on/off edges for its five
visible stimuli matched the earlier bright-pixel detector's original frame
indices exactly: 363/1176, 2207/3284, 4291/5368, 6401/7478 and 8465/9503.

Retained GLARE-W gray source-ROI traces from the timing report were replayed as
monochrome RGB measurements. All six illustrated onset/offset windows matched
the previous audit's exact detected frame: participant 300 trials 1 and 4, and
participant 332 trial 1. This verifies replay of those saved measurements; it
is not a fresh whole-cohort RGB validation. No full network-volume extraction
was started for this test.

Additional tests cover dim red, green and blue steps (3 camera units), one-frame
artifacts, camera exposure recovery, changing colour while continuously lit,
start-on recordings, early ramp precursors and exact same-frame timestamp
joining. An encoded dim-blue test retains a physical onset even when OCR fails
on that frame, leaving its timestamp blank. Legacy-bundle augmentation is
verified to preserve every original clock/OCR field without loading a model.
