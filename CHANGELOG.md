# Changelog

## Unreleased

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
