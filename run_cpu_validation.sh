#!/bin/bash -l
#SBATCH --job-name=GLARE-timestamp-cpu-validation
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --exclusive
#SBATCH --output=slurm-%j.out
#SBATCH --time=0-24:00:00
#SBATCH --partition=compute

# Validate the whole participant-300 video, not another bounded tuning window.
set -euo pipefail
: "${DATA_ROOT:?Set DATA_ROOT to the face-video root accessible on the compute node}"
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-GLARE-video-timestamp-extractor.sif}"
export APPTAINER_BIND="/run,/ptmp,/scratch,/tmp,/opt/ohpc,${HOME}"
export APPTAINERENV_GLARE_BENCHMARK_STORAGE_LABEL="nyx-ptmp"
export APPTAINERENV_GLARE_CONTAINER_SHA256
APPTAINERENV_GLARE_CONTAINER_SHA256=$(sha256sum "${CONTAINER_IMAGE}" | cut -d ' ' -f 1)

# Nyx has no task-binding plugin: retain exclusive, sequential, unbound runs.
time srun --exact --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" apptainer exec \
    --bind "${PWD}:/workspace" \
    --bind "${DATA_ROOT}:/data:ro" \
    "${CONTAINER_IMAGE}" \
    /app/.venv/bin/python - "/workspace/exports/cpu-validation-${SLURM_JOB_ID}" <<'PY'
"""Compare fresh full-video bundles using the existing strict audit helpers."""
import sys
from pathlib import Path

# stdin execution does not put the bound checkout on Python's import path.
sys.path.insert(0, "/workspace")
from glare_video_timestamps.benchmark import BASELINE, run_trial
from glare_video_timestamps.comparison import compare_bundles
from glare_video_timestamps.extraction import write_json

output = Path(sys.argv[1])
output.mkdir(parents=True, exist_ok=False)
report_path = output / "validation_summary.json"
report = {"complete": False, "cpu_placement_policy": "unbound_screening"}
write_json(report_path, report)
bundles = {}
candidate = {"cpu_threads": 8, "batch_size": 128, "enable_mkldnn": True}
for name, settings in (("reference", BASELINE), ("candidate", candidate)):
    print(f"Full-video {name}: {settings}", flush=True)
    # No frame bounds: decode the entire video and include full-input hashing.
    # The helper caps native threads in each fresh child before library imports.
    bundle, metrics = run_trial(["--input", "/data/300", "--recursive"],
                                output / name, settings, False)
    bundles[name] = bundle
    report[name] = {"settings": settings, "bundle": bundle.relative_to(output).as_posix(),
                    "metrics": metrics}
    write_json(report_path, report)
    print(f"  {metrics['extraction_wall_seconds']:.2f} seconds; inspect {name}/run.log", flush=True)

report["comparison"] = compare_bundles(bundles["reference"], bundles["candidate"])
report["mkldnn_confirmed"] = report["candidate"]["metrics"]["mkldnn_effective"] is True
report["complete"] = True
write_json(report_path, report)
print(f"Comparison: {report['comparison']}; MKL-DNN confirmed: {report['mkldnn_confirmed']}", flush=True)
print(f"Validation report: {report_path}", flush=True)
# Keep confidence-only differences explicit, just as in the bounded benchmark.
sys.exit(0 if report["comparison"]["status"] == "identical" and report["mkldnn_confirmed"] else 1)
PY
