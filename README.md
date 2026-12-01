# GLARE video timestamp exporter

Read the burned-in clock for every decoded face-video frame and detect visible
light-source on/off transitions. Failed OCR remains explicit; timestamps are
never interpolated, smoothed, padded or inferred from video FPS.

## Setup

Install FFmpeg and uv (0.12.20–0.12.x), then run from this repository:

```bash
ffmpeg -version
uv sync --locked
uv run --locked python install_models.py
```

Python 3.13 is selected by `.python-version` (supported: 3.11–3.13). Dependencies
and the PP-OCRv6_medium_rec model are pinned; initial setup needs internet.
Install the model before using multiple local workers. The cluster SIF already
contains it.

## Local extraction

The input root contains one video per participant, such as
`300/recording.avi`. Nested source directories are supported; the first folder
below the root is the participant ID, consistent with the AU exporter. Hidden
files are ignored; ambiguous multiple videos per participant are refused.

```bash
uv run --locked python extract_video_timestamps.py \
  --input /path/to/raw/experimental/face_video/raw --recursive \
  --output-folder /path/to/raw/experimental/face_video/exports/timestamps_v1.0.0 \
  --workers 1 --cpu-threads 2 --batch-size 128 --no-mkldnn
```

For one participant, supply its folder and omit `--recursive`. Direct video
inputs are supported. Local CPU thread counts can be adjusted to available
hardware; keep MKL-DNN off on an unverified platform. Portable defaults are
one worker, 10 threads, batch 32 and MKL-DNN off. Nyx uses the settings below.

A short installation check adds `--test-duration-frames 60` and uses a separate
output folder; `--test-start-frame N` selects a later segment. Bounded checks
retain source indices and explicitly record partial hashing scope.

## Cluster extraction (Nyx)

Use the existing `GLARE-video-timestamp-extractor.sif`. Updated code runs from
the bound checkout; no image rebuild is needed for these changes. A new Linux
installation can build it with:

```bash
apptainer build --fakeroot GLARE-video-timestamp-extractor.sif Apptainer.def
```

From a clean committed checkout:

```bash
DATA_ROOT=/path/to/raw/experimental/face_video/raw \
OUTPUT_ROOT=/path/to/raw/experimental/face_video/exports/timestamps_v1.0.0 \
sbatch run.sh
```

The runfile expects 24 videos and requests one exclusive CPU node, four workers,
32 CPUs, 32 GiB and 24 hours. Each worker uses eight threads, batch 128 and
MKL-DNN on. Each video retains its own sequential OCR/light state. Settings
are together near the top of `run.sh`; `CONTAINER_IMAGE` overrides the image path.
Worker count × threads must fit the Slurm allocation.

The destination must be new. Existing measurements are refused; there is no
resume or overwrite mode. After a failure, retain diagnostic logs, clean up the
failed export yourself and rerun from the beginning. Internal command/runfile,
image hash, batch summary and worker logs are under `logs/timestamps-JOB/`,
outside the publication folder. Local batch records default to the sibling
`OUTPUT_FOLDER-logs/`; `--log-folder` selects another location.
Do not change the checkout during extraction.

## Scientific settings

GLARE defaults are timestamp ROI `238 2 220 36`, enlargement 3×, confidence
threshold 0.9 and automatic observed format/precision. Use `--roi X Y W H`
for another display. A full date/clock overlay can use `--roi 2 2 456 36
--format datetime`. No recording date is invented for clock-only observations.

Invalid/low-confidence readings get two same-frame red-text isolation retries.
Accept only two valid, exactly agreeing readings, including fractional digits;
retain original text/status and both attempts. Valid first-pass readings are
never replaced. Neighbouring readings are not used to fill gaps.

Lamp ROI defaults to `970 0 100 70`. RGB changes use channel-specific noise
thresholds, persistence confirmation and the strongest observed local edge;
startup inference handles split edges. Existing thresholds and frame guards
are unchanged. Use `--no-light-detection` if no source is visible, or explicit
ROI/sensitivity options for another layout. Camera brightness is not lux.

## Published output

The requested destination is the dataset's `exports/timestamps_v1.0.0` folder:

```text
300/{frame_timestamps.csv,light_transitions.csv,qc.json,manifest.json}
```

Participant IDs remain strings in paths/manifests. GLARE has one recording per
participant; no new session labels are introduced. CSV is UTF-8, comma-delimited,
uses decimal points and has no DataFrame index. Empty cells mean unavailable;
zero is never substituted. JSON missing values are `null`.

`frame_timestamps.csv` retains schema 1.2.0 (23 columns), one row per decoded frame:

- `frame_index`: zero-based original source index.
- `timestamp`, `timestamp_kind`, `fraction_digits`, `timestamp_precision_s`,
  `clock_seconds`: accepted observed clock/date and its displayed precision.
  Whole seconds remain whole seconds; repeated timestamps are expected.
- `confidence`, `status`, `sequence_warning`: OCR evidence and uncorrected
  backward-clock/midnight warnings.
- `raw_text`, `normalized_text`, `ocr_method`, `original_confidence`,
  `original_status`, `ocr_retry_attempts`: retained first-pass/retry audit.
- `lamp_red_mean`, `lamp_green_mean`, `lamp_blue_mean`, `lamp_gray_mean`,
  `light_state`, `lights_on`, `lights_off`, `light_cycle_id`: unsmoothed camera
  measurements and detected state/edge flags. Cycle IDs are not trial numbers.

`light_transitions.csv` contains confirmed onset/offset frames, previous frame,
cycle, same-frame OCR/time precision/confidence/status, channel/edge/threshold
and quality status. Missing OCR leaves the physical event present with a blank
timestamp. No neighbour timestamp is substituted. Read clock strings as text
to retain their fractional digits; no timezone is inferred.

`qc.json` records frame coverage, OCR failures/recoveries, clock warnings and
light-event summaries. `manifest.json` records exact source/Git/lock/model
identity, software, settings and output hashes. Keep these with the CSVs.
Join AU and timestamp rows by `frame_index` only after verifying equal source
video SHA-256 hashes. No synchronized or trial-duration analysis is performed.

## Tests, benchmarks and provenance

```bash
uv run --locked python -m unittest discover -s tests -v
DATA_ROOT=/path/to/face_video/raw sbatch run_cpu_benchmark.sh --sweep mkldnn
```

The optional CPU benchmark uses fresh processes and bounded segments, retaining
correctness/confidence comparisons. It does not launch the production cohort.
Use `--help` for thread/batch sweeps. `benchmarks/check_ocr_retries.py` retains
the same-frame retry diagnostic against archived failed crops.

The single [test and benchmark reference](https://github.com/tscnlab/GLARE-py-feat-extractor/blob/main/docs/tests-and-benchmarks.md)
records historical results, including the corrected full v0.4.2 cohort. Faster
settings can change confidence even when timestamps/events match; cross-platform
bitwise equivalence is not promised. Old exports remain untouched.

The cohort exports were produced with release v1.0.0. Release v1.0.1 adds
the licence and citation metadata only; extraction behaviour is unchanged.

Version metadata is prepared as 1.0.1. Commit the tested source before cluster
execution and retain its exact commit and command. After tagging the reviewed
commit `v1.0.1`, append `--require-release` to require a clean matching release.
No tag is created by extraction. The installed `glare-video-timestamps` command
accepts the same options as the Python script.

## Licence

The source code in this repository is released under the [MIT Licence](LICENSE).
Third-party packages, container images and model weights are installed
separately and remain under their own licences.
