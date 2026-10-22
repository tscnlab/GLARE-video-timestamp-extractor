#!/bin/bash -l
#SBATCH --job-name=GLARE-video-timestamp-extraction

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --exclusive
#SBATCH --output=slurm-%j.out
#SBATCH --time=0-24:00:00
#SBATCH --partition=compute

set -euo pipefail
: "${DATA_ROOT:?Set DATA_ROOT to the face-video root accessible on the compute node}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-GLARE-video-timestamp-extractor.sif}"

export APPTAINER_BIND="/run,/ptmp,/scratch,/tmp,/opt/ohpc,${HOME}"
# Record storage/image identity once; this does not change OCR thread settings.
export APPTAINERENV_GLARE_BENCHMARK_STORAGE_LABEL="nyx-ptmp"
export APPTAINERENV_GLARE_CONTAINER_SHA256
APPTAINERENV_GLARE_CONTAINER_SHA256=$(sha256sum "${CONTAINER_IMAGE}" | cut -d ' ' -f 1)

time srun --exact --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" apptainer exec \
    --bind "${PWD}:/workspace" \
    --bind "${DATA_ROOT}:/data:ro" \
    "${CONTAINER_IMAGE}" \
    /app/.venv/bin/python /workspace/extract_video_timestamps.py \
    --input /data \
    --output-folder /workspace/exports/full-cohort \
    --recursive \
    --workers 4 --cpu-threads 8 --batch-size 128 --mkldnn \
    --expected-videos 24 \
    "$@"
