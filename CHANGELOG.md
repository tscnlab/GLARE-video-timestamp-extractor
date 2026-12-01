# Changelog

## Unreleased

## 1.0.1 — 2026-12-01

- Add the MIT licence and `CITATION.cff`; align package, Python and lockfile
  versions with the `v1.0.1` tag. No extraction, model or dependency change;
  the cohort exports produced with v1.0.0 remain valid.

## 0.4.2 — 2026-10-22

- Automatically retry invalid/low-confidence red clocks on the same frame using
  contrast and binary red-text isolation. Require two high-confidence agreeing
  readings; never replace a valid first pass or infer time from other frames.
  Preserve primary OCR and retry audit evidence in four new frame-CSV columns
  (bundle schema 1.2.0); record retry policy in cache configuration and counters
  in QC, with separate retry-preprocessing/inference timings.
- Real-model validation on all 89 rejected frames from job 1144090 recovers
  89/89, including 18/18 light-off readings, in 19.37 seconds of local retry
  processing. Preserve the original cohort exports; retain a reproducible
  targeted test script and separately archived frame/result evidence.
- Infer automatic initial lamp state from persistent neighbouring-window level
  changes, not the largest individual frame jump. Recover participant 315's
  split first onset without forcing genuinely initially lit videos to OFF.
  Preserve observed-edge localization and timestamp precision/rejection rules.
- Add split-onset/offset regression tests; replay on job 1144090's saved lamp
  measurements restores 30 cycles for participant 315 and leaves the other
  23 participants' event frames and light states unchanged. Original exports
  are not overwritten by this code change.

## 0.4.1 — 2026-10-22

- Align Python/package/lockfile/citation versions with the corrected `v0.4.1`
  release tag. The previous `v0.4.0` snapshot still reported version 0.3.0 and
  could not pass the matching-tag release guard. Preserve that historical tag;
  this correction does not alter extraction algorithms or model dependencies.
- Add portable `--workers` CPU video concurrency (default one), independent
  fresh processes with native thread caps, per-run/per-video logs, a single
  deterministic coordinator summary, input-count preflight, failure isolation
  and matching-export resume. Preserve the scientific output schema/algorithm.
- Prepare `run.sh` for all 24 videos on Nyx with four eight-thread workers,
  MKL-DNN on, batch 128, 32 CPUs/32 GiB and no test-frame bounds. Keep test and
  benchmark/paired-validation commands separate from the production run.
- Archive all saved benchmark tables and full participant-300 correctness/
  performance conclusions in a reproducible R Markdown report and HTML snapshot.
- Default the Nyx CPU benchmark submission to explicit exclusive-node unbound
  screening, recording the placement policy without requiring unsupported
  Slurm affinity enforcement. Preserve OCR thread limits and all correctness
  checks; reject contradictory unbound/affinity-guard options.
- Ignore generated Slurm logs and SIF images so their changing contents do not
  invalidate source provenance during an otherwise unchanged benchmark.
- Retain optional checked Slurm CPU binding (`BENCHMARK_PLACEMENT=bound`) on
  supported clusters, failing before OCR if the mask exceeds the requested
  budget or cannot support the reference/candidates. Record binding metadata.
- Expose validated CPU inference threads and MKL-DNN settings in the API/CLI
  and cache provenance, preserving defaults of 10 threads and MKL-DNN off.
- Add staged, seeded CPU sweeps using fresh sequential Python processes,
  per-trial native thread limits, timings, logs and exact scientific-output
  comparisons, with a portable runner and a small Slurm submission script.
- Record resolved Paddle backend mode where available so requested MKL-DNN
  acceleration is not mistaken for a confirmed accelerated run.
- Add dependency-free stage timings, first/subsequent OCR-batch diagnostics,
  process CPU/peak-memory measurements and selected hardware/thread/Slurm
  metadata without changing OCR, CSV/QC or light-detection behaviour.
- Report complete per-video processing times in the batch summary, excluding
  cache reuse from extraction throughput. Document profiling scopes/repeats.
- Make the 1,000-frame participant-300 baseline job request one task/10 CPUs,
  record its SIF digest and storage label, and propagate failures to Slurm.
- Raise the shared API/CLI minimum lamp edge from 2 to 5 camera units to reject
  the participant-300 dark-adaptation false cycle. All 60 real stimulus edges
  remain at their original frames in the saved whole-video measurements.
- Keep lower thresholds configurable for dim primaries and add regression
  coverage for persistent dark brightness changes and CLI/API defaults.

## 0.2.0 — 2026-10-08

- Per-frame physical light state/on/off flags and a dedicated transitions CSV.
- RGB-channel source-edge detection supporting white and dim coloured primaries.
- Noise-adaptive thresholds, local edge refinement, persistence confirmation,
  exposure-recovery guard and configurable source ROI/state parameters.
- Transition timestamps preserve same-frame observed precision; OCR failures
  leave explicit event-time gaps.
- Add light events to completed timestamp bundles without repeating OCR,
  preserving the original timestamp extractor provenance.
- Processing speed and per-video ETA in progress messages.
- Export schema 1.1.0; old clock-only exports can be explicitly augmented.

## 0.1.0 — 2026-10-08

- Independent file/folder video timestamp extractor and Python API.
- Per-frame CSVs preserve observed whole-second or fractional clock precision.
- Optional full date/time parsing, explicit precision rules and auditable OCR gaps.
- QC, video/model/output hashes, exact source/release provenance and citation metadata.
- Locked environment, safe export reuse, batch resume and staged publication.
- Verified with GLARE-W whole-second video and the supplied millisecond validation video.
