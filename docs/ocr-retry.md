# Same-frame red-clock retry

## Behaviour

Red-clock retry is automatic for GLARE recordings; there is no project-specific
switch. The normal model first reads every enlarged crop unchanged. Only an
invalid-format or low/nonfinite-confidence result is retried. The original crop
is still in the current batch, so no additional video seek/decode is needed.

Two variants remove background structure using red excess `max(0, R-max(G,B))`:

1. Contrast-normalized black glyphs on a white background.
2. The same red-text isolation with Otsu binary thresholding.

Both preserve the full red-text bounding box and decimal suffixes, with eight
pixels of white padding. Red support must exceed 20 camera units and 20% of the
crop's maximum red excess; absent red text skips prediction rather than passing
a blank image to OCR. The versioned parameters are explicit in `ocr.RETRY_POLICY`
and recorded in `manifest.json` extraction configuration.

Accept only if **both variants** pass the existing strict format/confidence
checks and agree exactly on the canonical timestamp, including fractional
digits. The smaller score is used as the selected confidence; it is not a
calibrated probability or independent statistical confirmation. A subsequent
video-level precision check still rejects missing/unexpected decimal digits.
Disagreement or failure leaves the original gap. Valid original readings are
never replaced. There is no suffix deletion, neighbour filling, interpolation,
FPS-based timing or use of expected stimulus duration.

## Audit/output changes

Bundle schema **1.2.0** retains one row per frame and adds four frame columns:
`ocr_method`, `original_confidence`, `original_status`, `ocr_retry_attempts`.
`raw_text` and `normalized_text` always retain first-pass evidence, so a recovered
timestamp need not be parseable from those original fields. Both retry texts,
scores and statuses are stored in the JSON audit column. Light-transition
columns are unchanged and copy the final same-frame reading/score as before.

QC records first-pass status counts, frames considered for retry, consensus
frames, and finally accepted recovered frames. Consensus frames rejected by
video precision are not counted as recovered. Separate preprocessing/inference
stage timings measure retry costs; primary OCR batch counters remain primary
only. Existing exact-output hashes protect the added audit fields too.

Retry policy and schema are part of cache validation. Old outputs cannot be
silently reused or overwritten under the new behaviour. Use a new full-run
output folder (for example `exports/full-cohort-red-retry`) and a new clean,
matching version/tag for `--require-release`; do not move the v0.4.1 tag or edit
the original cohort exports.

## Real-model check: the 89 failed frames from job 1144090

Evidence: `exports/ocr-retry-test-01/frames.json`, lossless `crops/*.png`,
`retry_summary.json`, and six `review-*.png` contact sheets. These generated
files are archived separately, not versioned or written into `full-cohort`.
The test seeds the retry with the **archived actual HPC first-pass readings**;
it does not assume that a new Mac first pass reproduces every HPC error.

| Measurement | Result |
| --- | --- |
| Failed same-frame crops tested | 89 |
| Recovered by two agreeing valid retries | 89/89 |
| Light-off crops recovered | 18/18 |
| Consensus score range | 0.999759793–0.999989867 |
| Retry preprocessing/inference/selection wall time | 19.37 s |
| Model | PP-OCRv6_medium_rec, existing cached weights |
| Execution | Local Mac, CPU, 2 native threads, MKL-DNN off, batch 32 |

The runtime excludes network crop collection and model construction, so it is
not a predicted complete HPC job duration. A normal extraction already has
both crops and the model loaded. This check is not another full-video run.

An additional six-frame end-to-end extraction around participant 301 frame
28531 (`exports/ocr-retry-integration/301/`) verified normal decoder, retry,
precision, annotation and schema/hash publication together. The Mac first pass
recognized five frames and failed one; the retry recovered that frame, yielding
six accepted rows with the original failed text retained. Its different primary
failure count illustrates why the 89-frame diagnostic explicitly retains the
original HPC observations rather than claiming identical first-pass errors
across backends/batch contexts.

I visually reviewed all 89 unmodified source-crop images on the six contact
sheets; their displayed clocks matched the selected retry values. All readings
also fell between the nearest accepted readings on either side, including the
15 frames spanning second boundaries. Those neighbour readings were only
post-hoc consistency checks and were not supplied to the retry algorithm.
Two preprocessing variants share the same recognizer, so agreement is not
proof of universal accuracy; future recordings still require normal QC.

The test checks source sizes and exact decoder frame positions and saves crop
SHA-256 hashes. Archived full-video hashes and model artifact hashes are
retained in its evidence, but this bounded diagnostic does not rehash all raw
videos. The same model artifact hashes match the original HPC model. No original
export was repaired, rehashed or overwritten.

Reproduce from the repository root, using your mounted raw-video root and a
new diagnostic output folder:

```bash
.venv/bin/python benchmarks/check_ocr_retries.py \
  --data-root /path/to/raw/face-videos \
  --exports-root exports/full-cohort \
  --output-folder exports/ocr-retry-test-02 \
  --model-dir /path/to/cached/PP-OCRv6_medium_rec
```

`--reuse-crops exports/ocr-retry-test-01` can substitute for `--data-root` when
the verified cached diagnostic crops are available. Unit tests cover no-red
skips, valid-original preservation, disagreement/low-confidence rejection,
decimal suffixes, malformed result counts and final video-precision rejection.
