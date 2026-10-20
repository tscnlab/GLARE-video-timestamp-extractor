# Step 2: tune one CPU model process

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
