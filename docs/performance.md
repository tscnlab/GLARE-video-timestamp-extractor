# Runtime estimate on the development Mac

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
`--light-events-only` can enrich existing completed clock exports using video
decoding and lightweight source measurements alone.
