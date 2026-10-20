#!/bin/bash -l
#SBATCH --job-name=GLARE-timestamp-cpu-benchmark
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --output=slurm-%j.out
#SBATCH --time=0-24:00:00
#SBATCH --partition=compute

set -euo pipefail

# Set DATA_ROOT when submitting; pass --sweep and other benchmark options as args.
: "${DATA_ROOT:?Set DATA_ROOT to the face-video root accessible on the compute node}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-GLARE-video-timestamp-extractor.sif}"
export APPTAINER_BIND="/run,/ptmp,/scratch,/tmp,/opt/ohpc,${HOME}"
export APPTAINERENV_GLARE_BENCHMARK_STORAGE_LABEL="nyx-ptmp"
export APPTAINERENV_GLARE_CONTAINER_SHA256
APPTAINERENV_GLARE_CONTAINER_SHA256=$(sha256sum "${CONTAINER_IMAGE}" | cut -d ' ' -f 1)

# The default screen includes participant 300's first real onset at frame 16132.
# Bind one task to the requested CPU budget, not the full exclusive node.
time srun --exact --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    --cpu-bind=verbose,threads apptainer exec \
    --bind "${PWD}:/workspace" \
    --bind "${DATA_ROOT}:/data:ro" \
    "${CONTAINER_IMAGE}" \
    /app/.venv/bin/python /workspace/benchmark_cpu.py \
    --input /data/300 --recursive \
    --output-folder "/workspace/exports/benchmark-cpu-${SLURM_JOB_ID}" \
    --max-affinity-cpus "${SLURM_CPUS_PER_TASK}" \
    --test-start-frame 15800 --test-duration-frames 512 \
    "$@"
