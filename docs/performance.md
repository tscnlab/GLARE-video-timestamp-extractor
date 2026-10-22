# Performance measurement

For current production settings and the full benchmark record, start with the
[saved report](benchmarks/benchmark-report.html) and its
[R Markdown source](benchmarks/benchmark-report.Rmd). `run.sh` now processes the
full cohort with four concurrent videos; it does **not** run the old baseline.
The sections below document the earlier instrumentation and timing definitions.

After baseline instrumentation, use the [step-2 CPU tuning guide](cpu-benchmark.md)
for staged thread, batch-size and MKL-DNN screens.

## Step 1: instrument the unchanged serial extractor

Extraction now records processing timings automatically, with no new
dependencies. The OCR model, batch size, CPU backend, per-frame observations and
whole-recording light detector are unchanged. No workers, GPU support or extra
warm-up predictions are introduced in this step.

### Run the first baseline on Nyx

At this historical profiling step, `run.sh` analyzed participant 300 from frame
0 for 1,000 frames, using one task and 10 CPUs. To reproduce a bounded baseline,
use the normal extractor explicitly, with a separate output folder, for example:

```bash
uv run --locked python extract_video_timestamps.py \
  --input /path/to/300 --recursive \
  --output-folder exports/benchmark-300-first-1000-frames \
  --workers 1 --cpu-threads 10 --batch-size 32 --no-mkldnn \
  --test-start-frame 0 --test-duration-frames 1000
```

The historical Slurm baseline retained `--exclusive`, reserving a whole node
even though one process used its requested CPUs. Record that reservation when
assessing efficiency. The current production script instead requests 32 CPUs
for four eight-thread video processes, retaining explicit storage/image identity
and nonzero exits for failed videos.

With the repository bound into the existing image, these changes need no
container rebuild. Results are written into a new folder:

```text
exports/benchmark-300-first-1000-frames/
  batch_summary.json
  300/
    manifest.json
    frame_timestamps.csv
    light_transitions.csv
    qc.json
```

Use a **different output folder for each repeat** (the `--output-folder` option).
Otherwise a matching completed export is reused, which is not an extraction
benchmark. Do not run two processes writing to the same bundle. Three fresh
repeats of the same frame window provide an initial baseline; keep each result
and its Slurm log. The first 1,000 frames are a smoke-test baseline, not a
representative light-transition benchmark. Later compare a longer window with
real transitions, and a full video to include full-input hashing costs.

### Where the measurements are

`batch_summary.json` contains current-invocation `exports[].wall_seconds` and
`exports[].frames_per_second`. These time the **entire per-video extraction
call**, including initialization, hashing, manifest publication and decoder
cleanup. The first fresh video loads the model; later fresh videos share it
(`model_already_loaded`). Reused exports have `reused: true` and null throughput,
not an artificially high frame rate. The batch-level `performance` counters
include discovery and shared provenance collection, ending before summary
serialization. Neither scope includes Python/CLI startup or container launch.
For concurrent extraction, each fresh process loads its own model; per-video
times exclude child startup but the overall batch wall time includes it.
`performance.process_cpu_scope` identifies coordinator-only CPU timing; use
`summed_video_process_cpu_seconds` and per-video metrics for completed video
work, not coordinator CPU time as a measure of worker activity. `execution`
records worker count, thread policy, inventory and the private per-run log
directory. The coordinator is the only batch-summary writer.
The shell's `time srun ...` includes launch overhead, but its user/system CPU
values describe the launcher, not reliable CPU usage of extraction on the node.

Each fresh video's `manifest.json` contains `performance.stage_wall_seconds`:

| Stage | Included work |
| --- | --- |
| `input_hashing`, `custom_model_hashing`, `model_artifact_hashing`, `output_hashing` | Separate integrity/provenance costs; bounded tests skip input hashing |
| `export_reuse_check` | Matching an existing bundle, including its output hashes |
| `decoder_setup_and_seek` | Open, geometry checks, source-frame seek and staging setup |
| `model_acquisition` | Obtain the recognizer; load it only if not already shared |
| `video_decoding` | `VideoCapture.read()`: source I/O and decoding, not decoding alone |
| `preprocessing_and_lamp_measurement` | Timestamp crop/resize and same-frame lamp pixels |
| `ocr_inference` | Fully consume `predict()`, including the backend's own preprocessing/results work |
| `ocr_retry_preprocessing`, `ocr_retry_inference` | Red-clock preprocessing and extra predictions for failed first-pass frames only; primary batch counters exclude these retries |
| `observation_parsing_and_writing` | Parse raw predictions and write intermediate observations |
| `timestamp_validation` | Validate format/precision/sequence and read/write the intermediate mapping |
| `lamp_measurement_loading`, `lamp_detection` | Read saved pixel measurements; then run the unchanged sequential state tracker |
| `final_csv_writing`, `qc_writing` | Enrich/write final CSVs and serialize QC |

Stages do not overlap. `other_wall_seconds` accounts for imports, metadata,
bookkeeping, progress messages and uninstrumented overhead. Buffered I/O means
these are application operation timings, not independent physical disk speeds.
`wall_seconds_before_publication` stops before writing the manifest itself,
publishing files and cleaning up; use the batch per-video time for end-to-end
comparisons. Timings are processing seconds, never inferred video duration.

`ocr_frames_per_second` is prediction-only throughput. `ocr_batches` separates
the first prediction batch from subsequent batches, counting a partial final
batch correctly. This is diagnostic, not a controlled steady-state benchmark:
there is no discarded warm-up, and subsequent batches may still warm up. For a
one-batch clip, subsequent throughput is null. A cached bundle retains the
original manifest's timings and runtime; consult the new batch summary for the
current invocation, rather than treating old timings as a fresh measurement.

### CPU, memory and reproducibility

`runtime.resources` in the manifest and batch summary records the CPU model,
host logical CPU count, process CPU affinity where supported, selected Slurm
allocation/thread environment variables, storage label and optional SIF hash.
Affinity and backend diagnostics can be unavailable on some systems; null/empty
values do not fail extraction. `runtime.ocr_backend_options` in fresh manifests
records exposed Paddle options, including `cpu_threads` and `enable_mkldnn`.
These are configured options, **not a measured OS thread count**. Collection is
best-effort because the backend exposes them through a private dictionary.
No thread settings are changed by profiling. Software versions, source commit,
lockfile and model hashes remain in the existing provenance fields.

For CPU runs, `exports[].mean_process_cpu_cores` is process CPU seconds divided
by wall seconds: approximately the average number of busy CPU-core equivalents,
not a percentage. Compare it with the actual affinity/allocation, not just the
host CPU count. It includes native threads in this Python process but excludes
child processes. The manifest also records
`process_lifetime_peak_rss_bytes`: peak resident memory for the process so far,
not an independent peak for each video. Earlier videos/model loading can set
this high-water mark. This is not a GPU-memory measurement.

For a local baseline, run the normal extraction command with the **same input,
frame bounds and OCR/light settings**, a fresh output folder, and a descriptive
storage label, for example:

```bash
GLARE_BENCHMARK_STORAGE_LABEL=mac-local uv run --locked python extract_video_timestamps.py \
  --input "/path/to/300" --output-folder exports/benchmark-local-01 \
  --recursive --test-start-frame 0 --test-duration-frames 1000
```

The storage label is user-supplied context, not an automatically verified
filesystem/mount location; do not put private absolute paths in it. The SIF
digest is likewise supplied by the runner via `GLARE_CONTAINER_SHA256`, and
is null when not provided. Original source paths and arbitrary environment
variables are not added to published bundles. Bounded tests retain their
existing filename/size/mtime identity policy; if copying inputs between
machines, verify their SHA-256 once separately to establish identical inputs.

Keep the CSV/QC hashes alongside speed measurements: faster processing only
counts as equivalent if frame indices, timestamps, OCR gaps and light events
remain equivalent. This instrumentation makes that comparison possible; it
does not yet select or implement a parallelism strategy.

## Historical runtime estimate on the development Mac

On 8 October 2026, the saved GLARE-W video inventory (last verified OCR anchor
frame + 1 for each participant) summed to **2,074,610 frames in 24 videos**.

A local benchmark used the same CPU recognizer and defaults as extraction:
`PP-OCRv6_medium_rec`, timestamp crop `[238, 2, 220, 36]`, 3× scale and batch
size 32. The input was actual timer crops from the supplied participant-55
millisecond validation video. One warm-up batch preceded three timed batches.

- Model import/initialization: about 2.1 s with cached weights.
- Timed OCR frames: 96.
- Timed OCR duration: 10.363 s.
- Steady short-run speed: **9.26 frames/s**.
- Projected dataset OCR: **62.2 hours**.

This measures recognition only. It excludes decoding, network reads, hashing
the full raw videos, CSV writing and thermal throttling during a multi-day run.
Budget approximately **3–4 days**, with longer possible if the laptop heats,
sleeps, the volume disconnects or the network is slow. An average participant
has about 86,442 frames: 2.6 hours of bare OCR, so about 3 hours is a practical
initial per-participant estimate. These are forecasts, not a completed full-run
benchmark. The older light-duration audit OCR-read selected frames only and is
not an appropriate runtime comparison for this every-frame export.

Progress prints now provide measured frames/s and remaining per-video hours.
They exclude one-off model loading/hash time before the decoding stage. The
new light measurements share the decoding pass and add no recognition calls.
