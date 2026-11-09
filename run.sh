#!/bin/bash -l
#SBATCH --job-name=GLARE-timestamps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --exclusive
#SBATCH --output=slurm-%j.out
#SBATCH --time=24:00:00
#SBATCH --partition=compute

# Measured Nyx settings; portable local defaults remain available in the CLI.
set -euo pipefail
# Report shell failures even when extraction has not started or stdout is redirected.
trap 'status=$?; printf "ERROR: %s:%s: %s (exit %s)\n" "$0" "$LINENO" "$BASH_COMMAND" "$status" >&2; exit "$status"' ERR
WORKERS=4
THREADS=8
BATCH_SIZE=128
EXPECTED_VIDEOS=24
: "${DATA_ROOT:?Set DATA_ROOT to the participant face-video root}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to a new publication export directory}"
: "${SLURM_JOB_ID:?Submit with sbatch}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-${PWD}/GLARE-video-timestamp-extractor.sif}"
LOG_ROOT="${PWD}/logs/timestamps-${SLURM_JOB_ID}"
for name in DATA_ROOT OUTPUT_ROOT CONTAINER_IMAGE; do
    if [[ "${!name}" != /* ]]; then printf -v "$name" '%s/%s' "$PWD" "${!name}"; fi
done
printf 'Job %s on %s\nInput: %s\nOutput: %s\nImage: %s\n' \
    "$SLURM_JOB_ID" "${HOSTNAME:-unknown}" "$DATA_ROOT" "$OUTPUT_ROOT" "$CONTAINER_IMAGE"
if [[ ! -d "$DATA_ROOT" ]]; then
    printf 'ERROR: Input directory does not exist or is inaccessible: %s\n' "$DATA_ROOT" >&2
    exit 2
fi
if [[ ! -f "$CONTAINER_IMAGE" || ! -r "$CONTAINER_IMAGE" ]]; then
    printf 'ERROR: Container image is missing or unreadable: %s\n' "$CONTAINER_IMAGE" >&2
    exit 2
fi
[[ "${SLURM_JOB_NUM_NODES:-1}" == 1 ]]
(( WORKERS * THREADS <= SLURM_CPUS_PER_TASK ))
mkdir -p "$(dirname "$OUTPUT_ROOT")" "$(dirname "$LOG_ROOT")"
mkdir "$OUTPUT_ROOT" "$LOG_ROOT"
cp run.sh "$LOG_ROOT/run.sh"
printf 'DATA_ROOT=%q OUTPUT_ROOT=%q CONTAINER_IMAGE=%q sbatch run.sh ' \
    "$DATA_ROOT" "$OUTPUT_ROOT" "$CONTAINER_IMAGE" > "$LOG_ROOT/command.txt"
if (( $# )); then
    printf '%q ' "$@" >> "$LOG_ROOT/command.txt"
fi
printf '\n' >> "$LOG_ROOT/command.txt"
export APPTAINERENV_GLARE_CONTAINER_SHA256
APPTAINERENV_GLARE_CONTAINER_SHA256=$(sha256sum "$CONTAINER_IMAGE" | cut -d ' ' -f 1)
printf '%s  %s\n' "$APPTAINERENV_GLARE_CONTAINER_SHA256" "$CONTAINER_IMAGE" > "$LOG_ROOT/container.sha256"
export APPTAINERENV_SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"
exec srun --exact --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    apptainer exec --cleanenv --bind "$PWD:/workspace:ro" \
    --bind "$DATA_ROOT:/data:ro" --bind "$OUTPUT_ROOT:/exports" --bind "$LOG_ROOT:/logs" \
    "$CONTAINER_IMAGE" /app/.venv/bin/python /workspace/extract_video_timestamps.py \
    --input /data --output-folder /exports --log-folder /logs --recursive \
    --workers "$WORKERS" --cpu-threads "$THREADS" --batch-size "$BATCH_SIZE" --mkldnn \
    --expected-videos "$EXPECTED_VIDEOS" "$@"
