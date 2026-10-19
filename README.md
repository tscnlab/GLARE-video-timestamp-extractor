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

The Apptainer build runs `install_models.py` and stores the default recognition
model in `/opt/paddlex`. The image sets `PADDLE_PDX_CACHE_HOME` to that location,
so the extractor can use the bundled model without downloading it at runtime.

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

A GLARE participant input creates (whether selected as a recursive root, a
numeric participant folder, or a video inside that folder):

```text
exports/
  300/
    frame_timestamps.csv
    light_transitions.csv
    qc.json
    manifest.json
  batch_summary.json
```

A recursive root preserves relative parent directories, for example
`exports/300/`, or `exports/300/session/` for a nested recording. It does not
add the recording filename as another participant subfolder. A direct input
folder named `300`, or a video inside it, also exports to `exports/300/`.
Generic top-level videos outside numeric participant folders use
`exports/video_stem/`. Each participant/session must contain one video;
multiple recordings mapping to the same bundle are rejected before extraction.

### Every field in `frame_timestamps.csv` (schema 1.1.0)

All 19 columns are listed individually below, in export order. There is one row
per decoded frame, including rejected OCR readings, and no CSV index column.
An empty cell means unavailable/not applicable, never zero by implication.

| Field | Type / units | Meaning |
| --- | --- | --- |
| `frame_index` | Integer, zero-based | Original decoded frame index, in decoder order. |
| `timestamp` | String | Accepted observed clock or datetime, with its displayed fractional digits preserved. Blank for rejected OCR. No timezone is inferred. |
| `timestamp_kind` | String | `clock` or `datetime`; blank for rejected OCR. |
| `fraction_digits` | Integer | Number of observed fractional digits, 0–6; zero for whole-second clocks, blank for rejected OCR. |
| `timestamp_precision_s` | Decimal, seconds | Display quantum: `1`, `0.1`, `0.001`, etc. Blank for rejected OCR. Not an accuracy estimate. |
| `clock_seconds` | Decimal, seconds | Observed seconds since midnight, including observed fractional digits. Does not include the date or unwrap midnight; blank for rejected OCR. |
| `confidence` | Number, score | OCR recognition score, usually 0–1, retained even for rejected readings; blank if nonfinite. Not a calibrated timing-accuracy probability. |
| `status` | String | `recognized`, `invalid_format`, `low_confidence`, `unexpected_precision`, or `unexpected_format`; definitions below. |
| `sequence_warning` | String | Blank normally; `timestamp_moved_backwards` or `midnight_rollover` when an accepted reading decreases relative to the preceding accepted reading. No correction is made. |
| `raw_text` | String | Original OCR text, including failed readings. CSV quoting preserves embedded separators. |
| `normalized_text` | String | Auditable whitespace/glyph normalization of OCR text, even if rejected; not necessarily a valid timestamp. |
| `lamp_red_mean` | Number, camera units 0–255 | Unsmoothed mean red value within the source ROI; blank when light detection is disabled. |
| `lamp_green_mean` | Number, camera units 0–255 | Unsmoothed mean green value within the source ROI; blank when light detection is disabled. |
| `lamp_blue_mean` | Number, camera units 0–255 | Unsmoothed mean blue value within the source ROI; blank when light detection is disabled. |
| `lamp_gray_mean` | Number, camera units 0–255 | Mean OpenCV grayscale value within the source ROI; blank when light detection is disabled. Not lux or luminance. |
| `light_state` | String | Inferred `ON`, `OFF`, `UNKNOWN` for an unclassifiable steady source in automatic mode, or `DISABLED`. |
| `lights_on` | Integer flag | 1 on a confirmed onset frame only, 0 on other frames; blank when light detection is disabled. Not an interval label. |
| `lights_off` | Integer flag | 1 on a confirmed offset frame only, 0 on other frames; blank when light detection is disabled. Not an interval label. |
| `light_cycle_id` | Integer or blank | One-based detected onset-cycle ID, from its onset through its offset frame inclusive. Blank outside a detected cycle, for an unpaired initial offset, or when detection is disabled. Not a study trial number. |

OCR status meanings:

- `recognized`: parsed, meets the confidence threshold, and matches the
  recording's selected format and precision.
- `invalid_format`: normalized text does not parse as the requested supported
  clock/datetime format, including invalid dates/times.
- `low_confidence`: text parses, but its score is below the configured threshold
  or nonfinite.
- `unexpected_precision`: a high-confidence parsed reading has a different
  fractional-digit count from the selected precision, or no compatible precision
  could be selected.
- `unexpected_format`: a high-confidence parsed reading has the selected
  precision but a different timestamp kind from the recording's selected kind.

### Every field in `light_transitions.csv` (schema 1.1.0)

All 16 columns are listed below, in export order. This CSV contains one row per
confirmed physical edge. With detection disabled or no confirmed edges, it is
still created with a header and no data rows. It has no trial/condition columns.

| Field | Type / units | Meaning |
| --- | --- | --- |
| `transition_id` | Integer, one-based | Sequential event ID in video order; each on or off event has its own ID. |
| `cycle_id` | Integer or blank | One-based onset-cycle ID shared by a detected onset and its subsequent offset. Blank for an initial offset without an observed onset. |
| `transition` | String | `lights_on` or `lights_off`. |
| `frame_index` | Integer, zero-based | Observed event frame, matching the per-frame CSV; confirmation does not shift the event to a later frame. |
| `previous_frame_index` | Integer, zero-based | `frame_index - 1`: the frame immediately before the measured brightness step. |
| `timestamp` | String | Exact accepted OCR timestamp from the event frame, or blank when OCR is rejected. Never copied from a neighbouring frame or interpolated. |
| `timestamp_kind` | String | Same-frame `clock` or `datetime`; blank when OCR is rejected. |
| `fraction_digits` | Integer | Same-frame observed fractional-digit count; blank when OCR is rejected. |
| `timestamp_precision_s` | Decimal, seconds | Same-frame display quantum, not event-time accuracy; blank when OCR is rejected. |
| `clock_seconds` | Decimal, seconds | Same-frame observed seconds since midnight, not unwrapped or date-inclusive; blank when OCR is rejected. |
| `ocr_confidence` | Number, score | Same-frame `confidence` from `frame_timestamps.csv`, including rejected OCR scores; blank if nonfinite. |
| `timestamp_status` | String | Same-frame OCR `status`; uses the five status values defined above. |
| `edge_channel` | String | Channel supplying the largest directional change divided by its threshold: `red`, `green`, `blue`, or `gray`, depending on settings. |
| `edge_change` | Number, camera units | Signed one-frame change in the selected channel's ROI mean: current minus previous frame; positive for on, negative for off. |
| `edge_threshold` | Number, camera units | Positive effective threshold for the selected channel: maximum of the configured minimum edge and noise multiplier × robust frame-difference noise. |
| `quality_status` | String | `confirmed`, `unpaired_offset`, `confirmed_no_timestamp`, or `unpaired_offset_no_timestamp`. An unpaired offset has no observed onset; `_no_timestamp` means the event frame's OCR was rejected. The physical event is retained. |

No duration is inferred in either CSV. Pair events by `cycle_id` downstream and
respect timestamp precision when calculating durations. A flagged backward
reading can still appear in the event CSV: check its corresponding per-frame
`sequence_warning` and QC, because that warning is not an event CSV column.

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

### Visual example: adjacent frames and brightness edges

![Lamp and original whole-second clock crops immediately before/after on and off transitions in three GLARE-W trials. No participant faces are shown.](docs/assets/transition_crops.png)

The columns show the frame before onset, the detected onset frame, the frame
before offset, and the detected offset frame. For participant 300, trial 1,
the source turns on at frame 16132 displaying `15:00:15` and off at frame 17016
displaying `15:00:51`. Adjacent frames can legitimately share the same
whole-second clock reading; the extractor does not invent subsecond times.
The larger lamp crops are for visual inspection, not the measurement ROI.

![Unsmoothed mean lamp grayscale values around those GLARE-W transitions. Dashed lines mark the observed edge; horizontal positions are original frames relative to that edge, not nominal video seconds.](docs/assets/lamp_edge_profiles.png)

These are the lamp/clock evidence panels from figures 2 and 3 of the
GLARE-W light-duration report. Their grayscale traces illustrate the physical
step-detection principle. They are **not** a newly run whole-cohort RGB export:
the original audit used trial-local gray search windows and a fixed threshold;
this extractor scans the recording with configurable RGB noise thresholds,
persistence confirmation and state tracking, as described below. Cached trace
replay checks are documented in [validation](docs/validation.md).

For colour/one-primary recordings, the same idea operates on separate red,
green and blue traces, so a dim red or blue step need not survive grayscale
weighting. The figures above show real white-light data, not validation of every
coloured stimulus. A colour switch while the source remains on is not exported
as a separate on/off cycle.

Figure source, reproduction details and original frame/trace evidence are
documented in [the asset notes](docs/assets/README.md). The images are bundled
in this repository, so the README does not depend on a mounted raw-data volume
or a local `file://` report link.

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
`--lamp-min-edge` (default 5 mean camera units) and `--lamp-noise-multiplier`
(default 8) times robust frame-difference noise. Three neighbouring frames
confirm persistence. The strongest observed edge within an eight-frame window
is retained, preventing a small ramp precursor from borrowing confirmation
from the later large edge. A 30-frame post-off guard suppresses camera exposure
recovery. These are frame counts, not times inferred from nominal FPS.

The five-unit default rejects the small persistent brightness event observed
during participant 300's GLARE-W dark adaptation. Rechecking that full saved
lamp trace retains all 30 illuminated stimulus pairs at exactly their original
60 transition frames. The detector does not assume an experiment start time or
exclude a fixed initial duration; it still needs visual QC for other recordings.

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
  --input "/path/to/video.avi" --output-folder exports/test \
  --test-start-frame 1200 --test-duration-frames 60
```

`--test-start-frame` is a zero-based source-video frame and defaults to zero;
`--test-duration-frames` is the number of frames to analyze and defaults to all
remaining frames. Setting either option to a non-default value marks the export
as `bounded_test`. Exported frame indices remain absolute source indices. No
video duration is inferred from container FPS.
Full runs SHA-256 hash the original video; bounded tests use filename, size and
mtime to avoid reading a multi-gigabyte file solely to hash a tiny test.

## Runtime

CPU inference can be configured explicitly with `--cpu-threads` (default 10)
and `--mkldnn` / `--no-mkldnn` (default off). Use `benchmark_cpu.py` for
sequential, fresh-process thread/batch/MKL-DNN screens with correctness checks;
see the [CPU tuning guide](docs/cpu-benchmark.md). No parallel extraction
workers or GPU dependencies are added by this benchmark.

Each fresh export records stage timings, first/subsequent OCR-batch timings,
CPU/thread/allocation metadata and process peak memory in `manifest.json`.
`batch_summary.json` reports complete per-video processing time and throughput;
cached exports are explicitly excluded from throughput measurements. No
timestamp or light-detection settings are changed by profiling. For the first
1,000-frame HPC baseline, run `sbatch run.sh` and inspect
`exports/benchmark-300-first-1000-frames/`.
See the [measurement guide](docs/performance.md) for timing boundaries,
CPU/memory interpretation and repeatable comparisons.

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
This repository uses `0.x.x` development versions until it is ready for its
first stable `1.0.0` release, alongside the other extractors. Development tags
identify reproducible snapshots, not a backward-compatibility promise. No
migration of earlier development exports is supported; regenerate them when
the schema or extraction settings change. No full GLARE-W extraction has yet
been completed.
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
