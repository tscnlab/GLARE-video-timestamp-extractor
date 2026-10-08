# GLARE-video-timestamp-extractor

Export a CSV mapping **every decoded video frame** to its burned-in clock or
datetime reading, together with visible light-source on/off transitions.
This package runs independently of Py-Feat and Pylids and can
be imported by light-duration or other analyses.

The extractor preserves the precision actually displayed. GLARE-W clocks such
as `14:49:31` stay whole-second readings for all frames displaying that second.
A clock such as `10:33:28.698` retains its three fractional digits. It never
interpolates, fills missing readings, adds `.000`, or uses nominal FPS to infer
timestamp fractions.

## Install

Python 3.11–3.13 is supported; `.python-version` selects Python 3.13. From this
repository, install the pinned environment with uv 0.12.20–0.12.x:

```bash
uv sync --locked
```

PaddleOCR defaults to CPU. Its first use downloads recognition model weights;
later runs reuse the local model cache. The package has no Py-Feat, PyTorch,
DeepLabCut or Pylids dependency. No separate FFmpeg executable is required:
OpenCV decodes the videos.

## Extract one video or a folder

```bash
uv run --locked python extract_video_timestamps.py \
  --input "/path/to/video.avi" --output-folder "/path/to/exports"
```

```bash
uv run --locked python extract_video_timestamps.py \
  --input "/path/to/face_video/raw" --output-folder "/path/to/exports" \
  --recursive
```

Several files/folders can follow `--input`. Folder recursion is opt-in. Hidden
files and Apple resource forks are ignored; the output subtree is excluded from
input discovery. Supported container suffixes are `.avi`, `.mp4`, `.mov`,
`.mkv`, `.m4v` and `.wmv`; decodability depends on the OpenCV backend.

The installed `glare-video-timestamps` command takes exactly the same arguments.

## Select the displayed timestamp

The default crop is `238 2 220 36` (x, y, width, height). It covers the top-left
clock **including a fractional suffix** in the supplied GLARE examples. Other
video layouts need an appropriate crop:

```bash
uv run --locked python extract_video_timestamps.py \
  --input "/path/to/video.mp4" --output-folder exports --roi 238 2 220 36
```

Recognition auto-detects:

- `HH:MM:SS` with no fraction;
- `HH:MM:SS.fraction`, with 1–6 observed digits (a comma also works);
- `YYYY-MM-DD HH:MM:SS[.fraction]`, or a slash-separated date, when the crop
  includes the date. Datetimes are normalized to an ISO `T` separator.

For the supplied full date-and-millisecond overlay, use `--roi 2 2 456 36
--format datetime` to include the displayed date as well as the clock. No date
is reconstructed from filenames and no timezone is inferred.

`--fraction-digits auto` selects the most common precision among valid readings
in the video. If OCR omits the fractional suffix in an otherwise millisecond
recording, that row is rejected as `unexpected_precision`; a fake `.000` reading
is never substituted. Explicit `--fraction-digits 0` or `--fraction-digits 3`
requires the observed precision you already know. Different videos in one batch
are detected separately. A single recording that intentionally changes display
format/precision should be exported in separately consistent recordings;
minority-format readings remain explicit gaps.

`--format clock` or `--format datetime` constrains parsing. Crop selection must
match the chosen format. OCR is not guaranteed to work for every font, angle or
overlay; inspect QC and adjust the crop/scale as necessary.

## Output contract

One file input creates:

```text
exports/
  video_stem/
    frame_timestamps.csv
    light_transitions.csv
    qc.json
    manifest.json
  batch_summary.json
```

A recursive root preserves relative directories, for example
`exports/300/01_data_video_recording_20250204T144824/`. Multiple videos for a
participant remain separate bundles. A basename collision is rejected before
extraction rather than overwriting another recording.

| CSV field | Meaning |
|---|---|
| `frame_index` | Zero-based decoded frame index; one row per frame. |
| `timestamp` | Recognized observed clock/datetime, preserving decimal digits; blank if rejected. |
| `timestamp_kind` | `clock` or `datetime`; blank for rejected rows. |
| `fraction_digits` | Number of fractional digits observed (0 for whole seconds). |
| `timestamp_precision_s` | Display quantum: `1`, `0.001`, etc. It is not an accuracy estimate. |
| `clock_seconds` | Observed seconds since midnight, preserving the observed fractional digits. |
| `confidence` | OCR model recognition score; not a calibrated timing-accuracy probability. |
| `status` | `recognized`, `invalid_format`, `low_confidence`, `unexpected_precision` or `unexpected_format`. |
| `sequence_warning` | Backward timestamp or natural midnight rollover; readings are never repaired. |
| `raw_text`, `normalized_text` | Original OCR result and auditable glyph/whitespace normalization. |
| `lamp_red_mean`, `lamp_green_mean`, `lamp_blue_mean`, `lamp_gray_mean` | Unsmoothed source-ROI camera measurements (0–255 units). |
| `light_state` | Camera-inferred `ON`, `OFF`, `UNKNOWN` for an unclassifiable steady source, or `DISABLED`. |
| `lights_on`, `lights_off` | 1 only on the detected physical transition frame, otherwise 0; blank when detection is disabled. |
| `light_cycle_id` | Pairing ID during a detected light interval, including its offset frame; blank when unpaired/outside it. |

Example whole-second output:

```csv
frame_index,timestamp,timestamp_kind,fraction_digits,timestamp_precision_s,clock_seconds
0,14:49:31,clock,0,1,53371
1,14:49:31,clock,0,1,53371
```

Example millisecond output:

```csv
frame_index,timestamp,timestamp_kind,fraction_digits,timestamp_precision_s,clock_seconds
0,10:33:28.698,clock,3,0.001,38008.698
```

Read `timestamp` as a string to retain display precision. A downstream parser
may represent both types as POSIXct/datetime internally; continue carrying
`timestamp_precision_s` so that whole-second observations are not mistaken for
precisely measured frame times. No unique timestamp is promised: repeated clock
readings are expected in low-resolution displays.

## Visible light-source transitions

Detection is on by default with `--lamp-roi 970 0 100 70`, the top-centre
source region used in the GLARE-W timing audit. Configure this region for other
camera layouts; use `--no-light-detection` when the source is not visible.

`light_transitions.csv` contains one row for each confirmed `lights_on` or
`lights_off` edge, with its original zero-based frame index, previous frame,
cycle ID, **same-frame OCR timestamp and its original precision**, edge channel,
edge magnitude, effective threshold and QC. Failed OCR leaves an event timestamp
blank and marks it `*_no_timestamp`; the physical event itself is retained.
The per-frame CSV also contains transition flags, source state and raw lamp
measurements. The flags identify individual transition frames; `light_state`
describes the inferred interval. They are physical video labels, not protocol
annotations and not indicators of exactly zero lux.

The method extends the consecutive-frame source-ROI changes used in the GLARE-W
light-duration analysis. Default `--lamp-channel rgb` tests red, green and blue
separately rather than down-weighting red/blue through gray conversion. It thus
supports white light and dim single-primary pulses in one recording. A colour
change while any selected channel remains lit does not create a spurious off/on
pair. No condition labels, stimulus duration or white-only brightness threshold
are assumed.

Sensitivity is explicit: the channel threshold is the greater of
`--lamp-min-edge` (default 2 mean camera units) and `--lamp-noise-multiplier`
(default 8) times robust frame-difference noise. Three neighbouring frames
confirm persistence. The strongest observed edge within an eight-frame window
is retained, preventing a small ramp precursor from borrowing confirmation
from the later large edge. A 30-frame post-off guard suppresses camera exposure
recovery. These are frame counts, not times inferred from nominal FPS.

For especially dim primaries, inspect the raw lamp traces and lower the minimum
edge if necessary:

```bash
uv run --locked python extract_video_timestamps.py \
  --input "/path/to/video.mp4" --output-folder exports \
  --lamp-roi 970 0 100 70 --lamp-channel rgb --lamp-min-edge 1
```

For rapid pulses or colour switching, reduce `--lamp-edge-window-frames` and
`--lamp-min-off-frames` to match the protocol (for example 1 and 0). This removes
some protection against camera artifacts. `--initial-light-state on/off` can
override automatic startup inference, which uses the first major edge's
direction. Steady clips without a usable edge have state `UNKNOWN` in auto mode.

Detection assumes a fixed ROI directly showing the source and some dark frames
for noise/reference calibration. Automatic camera exposure, movements/occlusion,
source saturation and signals below camera sensitivity require visual QC.
Synthetic tests cover dim red/green/blue pulses; true colour-camera sensitivity
still needs checking on the corresponding study's raw videos. This is not a
calibrated light meter. The clock precision rule remains unchanged: **a
whole-second clock yields whole-second event timestamps, never inferred ms**.

### Add lights to already completed timestamp exports

If you already extracted clocks with version 0.1.0, the expensive OCR need not
be repeated. With the same input/output layout, run:

```bash
uv run --locked python extract_video_timestamps.py \
  --input "/path/to/raw" --output-folder "/path/to/existing_exports" \
  --recursive --light-events-only
```

This explicit mode re-decodes video pixels and replaces each verified bundle
with light-enriched CSVs after successful staging. It preserves every original
timestamp/OCR field verbatim and records the original timestamp extractor
version, settings, model and CSV hash in `timestamp_origin`. It never loads OCR.
It refuses altered exports or a different raw video. It uses the existing
export's frame count, including bounded tests, and cannot be combined with a new
`--max-frames`/duration limit. Unfinished timestamp extractions still need OCR;
this mode operates only on completed bundles. Repeating identical augmentation
reuses its verified outputs.

## QC, errors and reruns

`qc.json` reports decoded/recognized/rejected counts, coverage, detected format
and precision, repeated readings, backward readings and midnight rollovers.
The quality status warns if coverage is below 90% or unexpected backward
readings occur. These warnings do not silently discard data. A parsed but
backward reading stays visible with `sequence_warning` for downstream review.
The `light_detection` section separately records effective channel thresholds,
noise, dark references, on/off counts, unpaired/incomplete cycles and events with
missing OCR. Inspect this alongside timestamp QC.

If decoding stops before the frame count reported by the video container, the
export fails and no incomplete mapping is published. Investigate that video's
decoder/container problem before treating a shorter result as a full export.
`batch_summary.json` retains per-video failures; the CLI exits nonzero when any
video fails. Successfully completed bundles are preserved.

Existing complete bundles are reused only when the source identity, extraction
settings/source fingerprint, dependency versions and output hashes match. A
different or incomplete export requires a new output folder or `--overwrite`.
Rerunning an interrupted batch resumes from completed bundles. Do not run two
processes writing the same output bundle concurrently.

## Short tests

```bash
uv run --locked python extract_video_timestamps.py \
  --input "/path/to/video.avi" --output-folder exports/test --max-frames 60
```

`--test-duration-seconds 5` is also available. It bounds the initial number of
frames using **nominal container FPS**, not burned-clock wall time; for damaged
or differently timed videos, `--max-frames` is clearer. Both modes are explicitly
marked `bounded_test` in the manifest and never mistaken for full extractions.
Full runs SHA-256 hash the original video; bounded tests use filename, size and
mtime to avoid reading a multi-gigabyte file solely to hash a tiny test.

## Runtime

The current CPU recognizer OCRs every frame. A warm-model benchmark on the
development Mac processed 96 actual clock crops in 10.36 s (~9.3 frames/s).
The saved GLARE-W inventory contains 2,074,610 frames across 24 videos: about
62 hours of OCR alone, with roughly 3–4 days sensible for a full run after
decoding, file/network IO and sustained-load slowdown. Progress now prints
observed frames/s and a per-video ETA. Keep the machine awake and the raw volume
available. This estimate applies to the default CPU model, crop, scale and batch
size; other hardware/settings can differ. The source-pixel pass is much cheaper
and does not require extra OCR. See [docs/performance.md](docs/performance.md).

## Citation and publication

Each `manifest.json` records package version, exact Git commit, tags, clean/dirty
state, source fingerprint, lockfile hash, relevant software versions, model
artifact hashes, raw-video identity and output hashes. Full-source filesystem
paths are not stored in published bundles. Keep CSV, QC and manifest together
when publishing exports without raw videos.

For final research exports, use a clean tagged checkout:

```bash
uv run --locked python extract_video_timestamps.py \
  --input "/path/to/raw" --output-folder "/path/to/final_exports" \
  --recursive --require-release
```

The guard refuses an untagged, dirty or unlocked checkout before loading OCR.
The timestamp-only release is `v0.1.0`; version `0.2.0` adds source transitions.
Cite the repository's published release URL
(and an archival DOI when available), plus the release and full commit listed
in the manifest. `CITATION.cff` supplies software citation metadata; no public
URL or DOI is invented before the repository is published.

The actual recognition model weights/configuration are hashed when available.
To repeat with archived weights instead of a later downloaded cache, pass
`--model-dir /path/to/archived/model`. Custom model hashes are also included in
cache matching. Default-cache reuse checks source/settings/software/artifact
integrity without reloading the model; it does not reread default cached model
weights. Keep the original manifest's model hashes for comparison.

## Use from another project

Install from a released checkout or, after publication, a version-pinned Git
URL. Python analyses can use the same implementation directly:

```python
from glare_video_timestamps import extract_video

manifest = extract_video(
    input_video="video.mp4",
    output_folder="exports/video",
    roi=(238, 2, 220, 36),
    fraction_digits="auto",
)
```

`extract_inputs([...], "exports", recursive=True)` provides folder/batch use.
R analyses can call the CLI once and then read `frame_timestamps.csv`; frame
indices join directly to frame-indexed AU/lamp measurements. Clock-only data
still need a date/timezone supplied by study metadata during synchronization.
This package does not modify light-duration analysis or existing AU exports.

## Development checks

```bash
uv run --locked python -m unittest discover -s tests -v
```

Tests cover timestamp parsing/precision, rollover, invalid and low-confidence
readings, missing millisecond suffixes, per-frame CSV integrity, safe reuse,
tampering, failed decoding, folder collision handling, and release provenance.
See [docs/validation.md](docs/validation.md) for the real-video validation results.
