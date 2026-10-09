# GLARE-W lamp and clock examples

`transition_crops.png` and `lamp_edge_profiles.png` are copied unchanged from
the GLARE-W light-duration analysis's evidence panels (report figures 2 and 3,
`fig-transition-crops` and `fig-lamp-profiles`). Only source-lamp and clock crops
are present; no participant faces or full video frames are included.

The original reproducible analysis creates these assets with
`scripts/make_evidence.py` from its configured video root and
`results/cohort_trials.csv`. Raw videos are intentionally not bundled here.
This repository carries the finished examples, not another raw-video analysis
pipeline or an OCR model dependency for building documentation.

| Participant | Trial / condition | Video basename | On frame | Off frame |
| --- | --- | --- | --- | --- |
| 300 | 1 / 5 | `01_data_video_recording_20250204T144824.avi` | 16132 | 17016 |
| 300 | 4 / 1 | `01_data_video_recording_20250204T144824.avi` | 21439 | 22309 |
| 332 | 1 / 5 | `01_data_video_recording_20250711T111859.avi` | 14116 | 14847 |

Frame indices are zero-based source-video indices. For each transition, the
crop panel shows the event frame and the preceding frame. Display crops are
lamp `[930, 0, 180, 100]` and clock `[238, 0, 141, 40]`, specified as x, y,
width, height. The measured grayscale source ROI is `[970, 0, 100, 70]`.
Trace windows span 50 original frames before and after each detected edge.
The traces have no temporal smoothing; the dashed line is the event frame,
not an interpolated timestamp or protocol marker. Camera units are not lux.

The original audit used gray edge searches located by trial metadata. The
extractor generalizes this to recording-wide RGB thresholds and state tracking.
These illustrative figures must not be interpreted as new validation of a
whole cohort or of coloured primaries. See `../validation.md` for the actual
extractor checks. A one-second clock remains a one-second observation even when
an individual transition frame is identified.

Checksums of the unchanged source figures (SHA-256):

```text
6c99d03eb9be46074729e3a914a7080cb974ae4b061c8a6f92357989717ec059  transition_crops.png
b94f6d8e33471aefb4c9da0babdc123f65d8505217bc7d5ffe9dd64c8b7b6a42  lamp_edge_profiles.png
```
