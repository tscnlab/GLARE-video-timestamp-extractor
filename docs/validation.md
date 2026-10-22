# Validation record

## Full-cohort audit and initial-state correction (job 1144090)

The v0.4.1 cohort run completed 24 full videos, totaling 2,074,610 frames,
in 4 h 20 min 42 s. All scientific artifact hashes, consecutive frame indices,
decoder counts and release provenance passed the audit. There were 89
`invalid_format` OCR gaps (99.99571% recognized) and no backwards timestamps.
Participant 300's scientific artifact hashes matched the prior full-video
validation (job 1141749) exactly.

### Split onset in participant 315

Twenty-three participants had 30 matched light cycles. Participant 315 had
29 onsets and 30 offsets because automatic startup inference inspected the
first frame jump exceeding half the recording's largest individual jump.
Its first onset spanned two frames (blue-channel steps approximately 62.12 and
63.93), both below that 66.89-unit threshold. The first qualifying edge was
therefore the offset at frame 18658, incorrectly implying an initially lit
recording. The clock/measurement rows themselves were preserved correctly.

The detector now infers startup direction from persistent changes between the
same neighbouring-frame median windows used for confirmation. This recognizes
split transitions while rejecting isolated spikes and retaining relative
major-edge selection over small dark-adaptation changes. Event localization
is unchanged: the strongest observed local step is retained, not interpolated.
Explicit `--initial-light-state on/off` overrides still work as before.

Replaying this version on each participant's saved RGB/gray measurements,
with the recorded light parameters, recovers 30 onsets/30 offsets for 315
(first onset frame **17707**, observed clock **17:36:46**). All event indices
and per-frame light states for the other 23 participants are unchanged. Tests
cover split first onsets, split first offsets from genuinely lit starts,
dark-adaptation drift, flashes and exact event/timestamp joins. No OCR rerun
was needed for this diagnostic replay. It did not modify original exports.

### OCR gaps and recovery policy

All 89 invalid readings have a clock prefix followed by extra OCR characters,
for example `17:10:241`; the strict parser correctly rejects them rather than
silently truncating. Eighteen gaps coincide with observed offsets across 14
participants, and no onset timestamp is missing. In sampled raw-frame failures
and neighbouring/control crops for participants 300, 301
and 321, the red same-frame clock is legible while the image background changes
or has sharp brightness boundaries. Contrast/background sensitivity is a
plausible explanation, not proof of a particular camera/codec mechanism.

Of the 89 gaps, 74 have the same nearest accepted reading on either side;
15 have different readings across a clock-second boundary. Neither case is
automatically filled. In particular, equal neighbour readings are a consistency
check, not an independently observed replacement on the target frame.

The scientifically preferred recovery is a new observation of the **same
source frame**: a targeted OCR retry using documented crop/contrast/red-text
isolation, followed by frame-level human review of unresolved or disagreeing
cases. Retain original raw OCR/status, the verified source-frame identity,
retry settings/model versions, recovered reading, method and reviewer. Use
neighbours only for QC, preserve whole-second display precision, and leave
unreadable cases missing. Do not automatically strip trailing digits, average
adjacent times, fill from nominal FPS, or force an expected trial duration.

The initial-state correction itself does not fill timestamps. A subsequent
same-frame red-clock retry is implemented and tested in [ocr-retry.md](ocr-retry.md).
No existing cohort CSV/QC/manifest has been edited.
Any corrected annotation/recovery output must be published separately with
updated provenance and hashes, preserving the original release outputs.

## Earlier bounded validation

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

## Light-transition validation (development)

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
on that frame, leaving its timestamp blank.
