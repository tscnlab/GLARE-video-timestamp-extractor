"""Internal one-video worker; native thread caps are set before this starts."""

import json
import sys
from pathlib import Path


def main():
    """Read a private stdin request and write one export/error record to JSON."""
    # Script execution must resolve the same package as the coordinating
    # checkout/wheel, even when called from an unrelated working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from glare_video_timestamps.batch import extract_job
    from glare_video_timestamps.extraction import write_json
    from glare_video_timestamps.light import LightConfig

    request = json.load(sys.stdin)
    options = request["options"]
    if options.get("lamp_config") is not None:
        options["lamp_config"] = LightConfig(**options["lamp_config"])
    result = extract_job(Path(request["video"]), Path(request["destination"]),
                         Path(request["output"]), request["provenance"], options)
    write_json(Path(request["result_path"]), result)
    # Per-video extraction errors are structured results, not lost worker
    # crashes. The coordinator finishes other videos and returns nonzero.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
