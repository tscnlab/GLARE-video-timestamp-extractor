#!/bin/bash -l
#SBATCH --job-name=GLARE-timestamp-cpu-benchmark
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --exclusive
#SBATCH --output=slurm-%j.out
#SBATCH --time=0-24:00:00
#SBATCH --partition=compute

set -euo pipefail

# Set DATA_ROOT when submitting; pass --sweep and other benchmark options as args.
: "${DATA_ROOT:?Set DATA_ROOT to the face-video root accessible on the compute node}"
# Nyx has no task-binding plugin. Use an exclusive node and explicit OCR thread
# limits for unbound screening; opt into checked binding only where supported.
BENCHMARK_PLACEMENT="${BENCHMARK_PLACEMENT:-unbound}"
srun_options=(--exact --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}")
case "${BENCHMARK_PLACEMENT}" in
    unbound)
        placement_options=(--unbound-screening)
        ;;
    bound)
        srun_options+=(--threads-per-core=1 --cpu-bind=verbose,threads)
        placement_options=(--max-affinity-cpus "${SLURM_CPUS_PER_TASK}")
        ;;
    *)
        printf 'BENCHMARK_PLACEMENT must be unbound or bound\n' >&2
        exit 2
        ;;
esac
CONTAINER_IMAGE="${CONTAINER_IMAGE:-GLARE-video-timestamp-extractor.sif}"
export APPTAINER_BIND="/run,/ptmp,/scratch,/tmp,/opt/ohpc,${HOME}"
export APPTAINERENV_GLARE_BENCHMARK_STORAGE_LABEL="nyx-ptmp"
export APPTAINERENV_GLARE_CONTAINER_SHA256
APPTAINERENV_GLARE_CONTAINER_SHA256=$(sha256sum "${CONTAINER_IMAGE}" | cut -d ' ' -f 1)

# The default screen includes participant 300's first real onset at frame 16132.
# CPU allocation is explicit in both modes; affinity is enforced only in bound mode.
time srun "${srun_options[@]}" apptainer exec \
    --bind "${PWD}:/workspace" \
    --bind "${DATA_ROOT}:/data:ro" \
    "${CONTAINER_IMAGE}" \
    /app/.venv/bin/python /workspace/benchmark_cpu.py \
    --input /data/300 --recursive \
    --output-folder "/workspace/exports/benchmark-cpu-${SLURM_JOB_ID}" \
    "${placement_options[@]}" \
    --test-start-frame 15800 --test-duration-frames 512 \
    "$@"
