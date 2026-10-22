# Step 2: tune one CPU model process

This is the retained **diagnostic/history guide**, not a required production
checklist. The current [benchmark report](benchmarks/benchmark-report.html)
collects the complete evidence and chosen settings; use `run.sh` for the full
cohort. No additional tuning campaign is needed before that run.

The normal extractor now accepts `--cpu-threads N` and `--mkldnn` /
`--no-mkldnn`. Defaults remain **10 threads, MKL-DNN off, batch size 32**:
the prior pinned Paddle default and explicit MKL-DNN setting. Both new settings
are recorded in `extraction_config`, so a bundle made with different settings
cannot silently be reused. Direct `extract_video()` callers can pass
`cpu_threads=N, enable_mkldnn=True`. Custom recognizer providers remain
responsible for configuring the models they return.

These controls are supported by the pinned PaddleOCR interface; acceleration
depends on the actual build/model/platform. See the official
[recognition documentation](https://paddlepaddle.github.io/PaddleOCR/main/en/version3.x/module_usage/text_recognition.html)
and [option handling](https://github.com/PaddlePaddle/PaddleOCR/blob/main/paddleocr/_common_args.py).
In particular, requesting MKL-DNN is not proof it ran: the backend can fall back.

## Run staged screens

`benchmark_cpu.py` runs **one trial at a time**, each in a fresh Python process
with one model. It uses the current interpreter, so the same code works locally
and inside Apptainer. It does not split videos, create parallel OCR workers,
change model weights, or install dependencies. All extractor arguments (crop,
light settings, confidence threshold, etc.) can be supplied unchanged.

Each invocation requires exactly one video and an explicit frame limit. Use a
new output folder under `exports/` (or outside the source checkout); existing
roots and `--overwrite` are rejected. Keep code/settings/storage fixed during
each comparison. A directory input is allowed if it resolves to one video.

Start on the Mac with the mounted participant directory:

```bash
GLARE_BENCHMARK_STORAGE_LABEL=mac-network-share \
uv run --locked python benchmark_cpu.py \
  --sweep threads \
  --input "/path/to/300" --recursive \
  --output-folder exports/cpu-threads-300-01 \
  --test-start-frame 15800 --test-duration-frames 512
```

This creates a serial reference (10 threads, batch 32, MKL-DNN off), then
screens **1, 2, 4, 8 threads**, holding the batch size and MKL-DNN setting fixed.
Candidate order is reproducibly shuffled (`--seed 0` by default). The reference
is a correctness control, not a fair warm-filesystem timing baseline: it always
runs first. There is no discarded warm-up prediction; first/subsequent batch
timings remain separate as in step 1.

Next, retain a promising thread count and screen **16, 32, 64, 128 frames per
batch**. The first Nyx screen favoured carrying 8 threads forward; this remains
a screening choice, not a validated production optimum:

```bash
uv run --locked python benchmark_cpu.py \
  --sweep batch-size --cpu-threads 8 \
  --input "/path/to/300" --recursive \
  --output-folder exports/cpu-batches-300-01 \
  --test-start-frame 15800 --test-duration-frames 512
```

Then compare **MKL-DNN off/on** at a promising thread/batch combination:

```bash
uv run --locked python benchmark_cpu.py \
  --sweep mkldnn --cpu-threads 8 --batch-size 64 \
  --input "/path/to/300" --recursive \
  --output-folder exports/cpu-mkldnn-300-01 \
  --test-start-frame 15800 --test-duration-frames 512
```

Keep `GLARE_BENCHMARK_STORAGE_LABEL` set consistently for all three invocations.
These are separate one-factor screens, not all 32 thread/batch/MKL-DNN
combinations. If an effect looks strongly batch/thread-dependent, repeat a
small neighbouring sweep rather than treating this as a guaranteed optimum.

The runner normally aligns `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`OPENBLAS_NUM_THREADS` and `NUMEXPR_NUM_THREADS` with each trial's `cpu_threads`
in the **child environment only**, before importing the inference libraries.
This avoids an inherited limit such as `OMP_NUM_THREADS=1` obscuring scaling.
Thus this axis tests a consistent native-thread budget, not Paddle's parameter
in isolation from all environment limits. To investigate that difference, run
a separate series with `--inherit-thread-env`; do not mix its measurements with
the default policy. The regular extractor never changes these environment
variables. Configured limits are not measurements of actual busy threads.

Generated `slurm-*.out`, `slurm-*.err` and `*.sif` files are ignored by Git, like
`exports/`. Otherwise a growing Slurm log in the repository can change the
dirty-checkout fingerprint between trials even when source files are unchanged.
The benchmark still checks full provenance: new/modified source remains visible
and incompatible software is not accepted. Keep custom-named logs under
`exports/` or explicitly ignore their generated paths too. Ignore rules do not
untrack files that were previously committed.

Add `--repeats 3` for repeated, shuffled candidate runs. A supplied
`--reference-folder exports/cpu-threads-300-01/reference/exports/300` skips
reference extraction, but its input, frame window, software provenance, model
hashes and all non-tuning settings must match. When switching windows or source
versions, generate a new reference. Neither references nor trial outputs are
overwritten or resumed automatically.

## Nyx

Keep the same SIF and `ptmp` inputs throughout the main comparison. The small
submission script requests one task and 10 CPUs explicitly, retains exclusive
node allocation for this controlled experiment, and uses a job-specific output
folder. It does not submit other jobs or start concurrent video processes.
Nyx reports `TaskPlugin=(null)`: its Slurm allocation does not enforce CPU
binding. The host and container probes both retained a 128-logical-CPU affinity
mask, including after importing NumPy. This is not an Apptainer/OCR failure.

The script therefore defaults to **explicit unbound screening**
(`BENCHMARK_PLACEMENT=unbound`). It retains the one-task/10-CPU step request,
exclusive node, one-at-a-time model processes and per-trial native thread
settings. It does not request CPU binding or require a restricted affinity
mask. The OS may place/migrate work within the inherited allowed CPU set.
A 128-CPU mask is expected on Nyx and does not mean OCR uses all 128 CPUs.
Actual process CPU consumption remains measured separately.

`benchmark_summary.json` records `cpu_placement_policy: "unbound_screening"`
and `max_affinity_cpus: null`; runtime metadata retains the actual affinity
mask. The mode is also printed in the Slurm log. Placement is a declared policy,
not a claim that inherited affinity was cleared: the benchmark does not change
CPU affinity itself. The direct Python CLI accepts `--unbound-screening` to
declare the same policy; without either placement option it records `inherited`.
Correctness checks, confidence review, fresh-output requirements and thread
settings are unchanged.

```bash
DATA_ROOT=/ptmp/lbickerstaff/GLARE-W-data-raw-face-videos \
sbatch run_cpu_benchmark.sh --sweep threads
```

Pass `--sweep batch-size --cpu-threads 8` or
`--sweep mkldnn --cpu-threads 8 --batch-size 64` for later screens. Additional
extractor/benchmark arguments follow the script name; last-supplied frame bounds
override its 15800/512 defaults. `CONTAINER_IMAGE` can override the SIF name.
The existing container works with the bound updated source; no rebuild is
required. On another cluster, adapt the partition/binds and allocation to local
policy. Exclusive allocation still reserves a whole node, not just 10 CPUs.
Unbound screening is intended for this exclusive-node experiment, not packing
processes onto shared nodes. Run configurations within the same job/node and
repeat finalists: uncontrolled placement adds uncertainty, especially for small
timing differences. Do not interpret this as a pinned-core benchmark.

### Optional checked binding on supported clusters

Where the site's Slurm task-binding support is configured, opt in explicitly:

```bash
BENCHMARK_PLACEMENT=bound DATA_ROOT=/path/to/face-video-root \
sbatch run_cpu_benchmark.sh --sweep threads
```

Bound mode requests one hardware thread per core and verbose thread binding in
the `srun` step, and passes `--max-affinity-cpus 10` to check the inherited mask
inside the container before OCR. It rejects masks wider than the budget or too
small for the reference/candidates. The report labels this `affinity_checked`,
not a guarantee of a particular physical-core topology. See the
[Slurm resource/binding documentation](https://slurm.schedmd.com/srun.html).
This mode is **not supported by the diagnosed Nyx configuration** and is not
needed for the current screen. There is no automatic fallback if its guard
fails. `--unbound-screening` and `--max-affinity-cpus` are mutually exclusive.

### Next run after job 1140426

Update the checkout on Nyx, including `.gitignore`, before submitting. No
container rebuild is required. Keep the previous results; there is no need to
repeat the unrestricted thread sweep simply to recover its readings. The new
batch-size sweep includes the original batch size 32 as its internal control:

```bash
DATA_ROOT=/ptmp/lbickerstaff/GLARE-W-data-raw-face-videos \
sbatch run_cpu_benchmark.sh --sweep batch-size --cpu-threads 8
```

This uses the same 15800/512 window and creates a **fresh reference** under the
updated source. Do not pass job 1140426's reference to the updated code. The
Slurm log and report should say **unbound screening**; an allowed CPU count of
128 is not an error in this mode. It intentionally removes the unsupported
binding requirement, rather than raising its limit to 128. Compare candidates
within the new screen; source/startup and node differences can affect comparisons
with the old run. Keep all scientific artifacts and confidence-difference
diagnostics for review.

Inspect the batch results before choosing the batch size for the MKL-DNN sweep;
the `64` example above is not an automatic selection. Then repeat shortlisted
settings on longer validation windows with three repetitions.

### MKL-DNN validation: job 1141284 and the next tuning runs

Job 1141284 compared MKL-DNN off/on at **8 threads, batch size 16**, with
three repetitions of participant 300's frames **15800–19895** (4096 frames).
The evidence is in `exports/benchmark-cpu-1141284/` and
`exports/slurm-1141284.out`; these generated files are not versioned. Source
was commit `6fc3e2dfa1b9`, with the same container/model and unbound exclusive-node
policy throughout. Timings below are extraction wall time, including model
loading, decoding, OCR and export work, not inference-only time.

| Setting | Three extraction times (seconds) | Median frames/s | Peak RAM range (GiB) |
| --- | --- | --- | --- |
| MKL-DNN off | 896.61, 870.43, 875.28 | 4.68 | 0.81–0.83 |
| MKL-DNN on | 122.23, 118.44, 118.01 | 34.58 | 1.06–1.15 |

The median fell from **875.28 to 118.44 seconds**: **7.39× faster**, or 86.47%
less wall time. The resolved backend was `mkldnn` in every enabled trial and
`paddle` in every disabled trial. All six candidates completed without errors.

The audit rehashed all three scientific artifacts in every bundle, reran
`comparison.compare_bundles()` against the reference, checked contiguous frame
indices, and compared artifact hashes between repetitions of the same setting:

- Every run retained and recognized all 4096 frames; integrity and quality
  passed, with no rejected frames or backwards timestamps.
- All timestamp text, statuses, frame coverage, lamp measurements and event
  fields other than confidence matched the reference. The observed transitions
  were on at frame 16132 (`15:00:15`), off at 17016 (`15:00:51`), and on at
  19667 (`15:02:41`). The final unclosed cycle is expected because this window
  ends while the lamp is on; it is not an extraction failure.
- Enabled trials differed from the reference in 2302 frame confidence scores,
  by at most `0.000035881996154785156`; two event confidence scores differed
  by at most `0.00000005960464477539063`. Minimum accepted confidence was
  approximately 0.959, above the unchanged 0.9 threshold. No acceptance decision
  changed. The mean-confidence QC field changed accordingly.
- Within each setting, all three repetitions produced byte-identical frame CSV,
  transition CSV and QC files. The final exit code 1 remains the intentional
  confidence-review signal, not a crash. No comparison tolerance was relaxed.

**Decision:** keep MKL-DNN enabled for further tuning on this Nyx CPU/container/
model combination. The repeated benefit is decisive for this workload; it is
not proof of identical behaviour on every participant or platform. Keep normal
extractor defaults unchanged pending wider/full-video validation. In particular,
do not assume a Mac build will activate the same backend.

First revisit **1, 2, 4, 8 threads**, holding MKL-DNN on and batch size 16 fixed.
From the repository directory on Nyx, set `DATA_ROOT` to the existing face-video
root, then submit:

```bash
sbatch --export=ALL run_cpu_benchmark.sh \
  --sweep threads --mkldnn --batch-size 16 \
  --test-start-frame 15800 --test-duration-frames 4096 \
  --repeats 3 --seed 0
```

`DATA_ROOT` must be exported before submission, for example
`export DATA_ROOT=/path/to/face-video-root`. The existing runner already supports
this sweep; no extraction or submission code change, dependency installation or
container rebuild is needed. Keep the current unbound/exclusive policy and SIF.
This creates a fresh 10-thread/batch-32/**MKL-DNN-off** correctness reference
and 12 sequential **MKL-DNN-on** candidates. The reference is not a competitor
in the enabled thread sweep. Do not reuse job 1141284's reference if software
provenance changed, even if only documentation/tests changed. Do not edit the
checkout while the job runs.

Inspect this thread sweep before choosing a thread count; do not run the batch
sweep at an assumed winner. Then set and export `CHOSEN_THREADS` to the selected
count and run:

```bash
sbatch --export=ALL run_cpu_benchmark.sh \
  --sweep batch-size --mkldnn --cpu-threads "${CHOSEN_THREADS:?Select the thread count first}" \
  --test-start-frame 15800 --test-duration-frames 4096 \
  --repeats 3 --seed 0
```

This screens batch sizes 16, 32, 64 and 128 under the selected enabled thread
budget, with a fresh reference. Compare repeated end-to-end timings, confirmed
backend, correctness, CPU use and peak memory; near-ties favour fewer resources.
The two stages are not a full interaction grid or a guarantee of a global
optimum. Retain the incumbent 8-thread/batch-16 result as a control, and revisit
neighbouring thread counts only if the batch results suggest an interaction.
Do not move to concurrent videos or within-video workers in these runs.

### Enabled thread tuning: job 1141408 and the batch-size sweep

Job 1141408 completed all 12 trials (three repetitions per thread count), with
MKL-DNN enabled, batch size 16 and frames 15800–19895. Evidence is retained in
`exports/benchmark-cpu-1141408/` and `exports/slurm-1141408.out`. The source was
again clean commit `6fc3e2dfa1b9`; placement remained unbound on an exclusive
node. Unlike job 1141284 on compute-27, this job ran on compute-22.

| Threads | Median extraction seconds | Extraction range (seconds) | Median frames/s | Median busy CPU cores |
| --- | --- | --- | --- | --- |
| 1 | 701.93 | 701.79–702.11 | 5.84 | 1.01 |
| 2 | 367.49 | 367.19–371.49 | 11.15 | 2.02 |
| 4 | 203.70 | 203.47–205.20 | 20.11 | 4.01 |
| 8 | 118.79 | 117.78–120.78 | 34.48 | 7.92 |

The same hash-verification, CSV comparison and contiguous-frame audit described
above passed for every trial: all 4096 frames were recognized, integrity/quality
passed, MKL-DNN was confirmed active, and the three light transitions remained
at frames 16132, 17016 and 19667. All 12 candidates' frame CSV, transition CSV
and QC hashes were identical across both thread counts and repetitions. These
also matched the enabled outputs of job 1141284. Against the fresh disabled
reference, the differences were the same confidence-only changes documented
above (2302 frame scores, maximum delta `0.000035881996154785156`, and two event
scores). Exit code 1 is still the intentional review signal, not a failed trial.
The window still ends with an expected unclosed light cycle. Peak process RAM
across all candidates was approximately 0.98–1.13 GiB.

**Decision:** carry **8 threads** into the enabled batch-size sweep. It was
1.71× faster than four threads and 5.91× faster than one thread for this single
video; its median was within 0.3% of job 1141284's enabled median on the other
node. Eight is the fastest **tested** thread count, not a demonstrated global
optimum: enabled counts above eight have not been screened. This is not a
concurrent-video throughput comparison.

With `DATA_ROOT` exported as above, run this next from the Nyx checkout:

```bash
sbatch --export=ALL run_cpu_benchmark.sh \
  --sweep batch-size --mkldnn --cpu-threads 8 \
  --test-start-frame 15800 --test-duration-frames 4096 \
  --repeats 3 --seed 0
```

Keep the same SIF, input, frame window, thread-environment and placement policies.
This creates a fresh disabled correctness reference and screens batch sizes
**16, 32, 64 and 128**, three times each, with MKL-DNN on and eight threads.
Batch 16 is the internal control. Inspect the new results before selecting a
batch size; no extraction defaults, comparison tolerances or runtime code need
to change for this step. No container rebuild is required.

### Enabled batch tuning: job 1141747 and full-video validation

Job 1141747 completed all 12 enabled trials on compute-2, with eight threads,
three repetitions per batch size and the same 4096-frame window. Evidence is
in `exports/benchmark-cpu-1141747/` and `exports/slurm-1141747.out`.

| Batch size | Median extraction seconds | Extraction range (seconds) | Median frames/s | Peak RAM range (GiB) |
| --- | --- | --- | --- | --- |
| 16 | 118.77 | 117.87–118.86 | 34.49 | 1.03–1.13 |
| 32 | 117.70 | 116.27–117.88 | 34.80 | 1.14–1.20 |
| 64 | 117.09 | 117.03–119.19 | 34.98 | 1.35–1.36 |
| 128 | 112.58 | 112.42–112.86 | 36.38 | 1.97–1.98 |

The audit rehashed the artifacts, reran `compare_bundles()`, and checked every
frame index and QC report. All 4096 frames were recognized, integrity/quality
passed, MKL-DNN was confirmed active in every trial, and transitions stayed at
16132, 17016 and 19667. All 12 candidate scientific bundles had identical CSV/QC
hashes, also matching job 1141408's enabled outputs. Differences against the
disabled reference were exactly the previously documented confidence-only
changes; the nonzero exit still signals review rather than an extraction crash.

**Decision:** carry **MKL-DNN on, eight threads, batch 128** into full-video
validation for single-video speed on Nyx. Batch 128 reduced median wall time by
5.21% versus batch 16; its slowest repetition was faster than the fastest
repetition of every other batch size. This is a modest gain, not another large
acceleration: it uses approximately 2 GiB per process instead of 1.0–1.1 GiB.
Batch 16 remains a sensible lower-memory alternative for later portability or
concurrent-video work. Do not change global defaults or claim a global optimum.

Next validate the **entire participant-300 video**, including dark adaptation,
all light conditions and partial final batches, against a fresh normal-default
reference. The separate `run_cpu_validation.sh` leaves both existing run scripts
unchanged. From the updated checkout on Nyx, export `DATA_ROOT` as above and run:

```bash
sbatch --export=ALL run_cpu_validation.sh
```

The script runs the normal extractor twice, sequentially in fresh processes:
first 10 threads/batch 32/MKL-DNN off, then 8 threads/batch 128/MKL-DNN on. It
uses the existing benchmark subprocess helper to align native thread limits,
with the same exclusive unbound policy and container/storage provenance. There
are **no test-frame bounds**, so both runs include full-input hashing. A new
`exports/cpu-validation-JOBID/` contains reference/candidate logs, export bundles,
metrics and `validation_summary.json`. Existing roots are rejected, and source,
input/model/config compatibility and confidence comparisons remain strict.
The enabled backend must also be confirmed; confidence-only comparisons still
exit 1 after retaining the report. Any extraction failure stops the job and
leaves the partial report/logs for inspection.

Copy that entire validation folder plus `slurm-JOBID.out` back for review.
Check frame coverage, OCR failures and precision, all transition indices and
cycle pairing, the rejected dark-adaptation cycle, and confidence differences
near the acceptance threshold before adopting defaults or adding workers.
This is one paired correctness validation, not a repeated full-video timing
benchmark: the reference runs first and can warm filesystem caches. The disabled
full-video reference will dominate runtime; extrapolate from decoded frame
counts and measured processing throughput, not the video's nominal FPS. Several
participants and other target platforms still require validation afterward.
No model changes, new dependencies or container rebuild are required.

## Read the results and validate finalists

`benchmark_summary.json` retains the schedule, thread policy, each trial's
metrics/correctness result, failures, and per-candidate median extraction and
process times. Each `trial-NNN/` contains `run.log` and the normal `exports/`
bundle/summary. `reference/` has the same layout. Process wall time includes
Python startup; extraction wall time and detailed stage/OCR/CPU/peak-memory
metrics retain the step-1 definitions. Inspection/comparison happens after the
trial and is excluded from those timings. Do not edit source during a sweep:
source changes correctly make subsequent trials incompatible with the reference.

Comparison statuses are:

- `identical`: both CSVs and QC match the reference hashes exactly.
- `confidence_only`: frame/event fields and other QC agree, but confidence
  scores or their QC summary differ. Inspect these before accepting a speedup.
- `different`: timestamp/status/frame coverage, light events/measurements or
  other QC differs. The report identifies changed CSV rows and example frames.
- `incompatible`: input/window, software, weights or scientific settings differ.

Changed headers, missing/extra rows and shifted transition indices fail the
comparison. Corrupt hashes or failed processes remain explicit failures. No
unsupported candidate is silently retried with different flags. A non-identical
trial makes the runner exit nonzero **after retaining all results and finishing
the remaining candidates**; a failed reference stops the sweep. Review the QC
of the reference itself too: matching a poor reference is not proof of accuracy.
Thus a Slurm `FAILED` state with all trials completed and `confidence_only`
comparisons is a request for numerical review, not an OCR crash. This strict
policy is unchanged: small confidence deltas are not automatically accepted or
rounded away. Copy the complete new benchmark folder and Slurm log for review.

Check `mkldnn_effective` / `ocr_backend_options.resolved_run_mode` before
interpreting an off/on speed comparison. False means the resolved mode was not
MKL-DNN; null means it could not be verified. Do not call a fallback an MKL-DNN
benchmark, especially when comparing Mac and Linux builds.

For participant 300, the saved whole-video audit located the rejected
dark-adaptation edges at frames 2872/3491 and the first real on/off at
16132/17016. Useful later validation windows are therefore:

- `--test-start-frame 2600 --test-duration-frames 1100`: the false-cycle region.
- `--test-start-frame 15800 --test-duration-frames 1600`: a real on/off pair.

The 512-frame screen includes the real onset but not its offset. A 512-frame
window supplies several full batches even at size 128; very short clips cannot
reliably compare large batches. Repeat promising settings on longer windows
and several participants, then the whole participant-300 video, before choosing
production defaults. Prefer lower end-to-end time with unchanged scientific
outputs and a sensible CPU/memory budget, not inference FPS alone. A short
single-Mac screen does not establish the best HPC configuration.
For a final full-video comparison, use the normal extractor with the selected
CPU/batch/MKL-DNN options and a fresh folder, omitting test-frame bounds so
full-input hashing is included too.
