# Changelog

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
