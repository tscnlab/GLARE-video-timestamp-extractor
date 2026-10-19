#!/bin/bash -l
#SBATCH --job-name=GLARE-video-timestamp-extraction

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --exclusive
#SBATCH --time=0-24:00:00
#SBATCH --partition=compute

set -euo pipefail

export APPTAINER_BIND="/run,/ptmp,/scratch,/tmp,/opt/ohpc,${HOME}"
# Record storage/image identity once; this does not change OCR thread settings.
export APPTAINERENV_GLARE_BENCHMARK_STORAGE_LABEL="nyx-ptmp"
export APPTAINERENV_GLARE_CONTAINER_SHA256
APPTAINERENV_GLARE_CONTAINER_SHA256=$(sha256sum GLARE-video-timestamp-extractor.sif | cut -d ' ' -f 1)

time srun apptainer exec \
    --bind "${PWD}:/workspace" \
    --bind "/ptmp/lbickerstaff/GLARE-W-data-raw-face-videos:/data:ro" \
    GLARE-video-timestamp-extractor.sif \
    /app/.venv/bin/python /workspace/extract_video_timestamps.py \
    --input /data/300 \
    --output-folder /workspace/exports/benchmark-300-first-1000-frames \
    --recursive \
    --cpu-threads 10 --no-mkldnn \
    --test-duration-frames 1000
