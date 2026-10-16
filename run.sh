#!/bin/bash -l
#SBATCH --job-name=GLARE-video-timestamp-extraction

#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=0-24:00:00
#SBATCH --partition=compute

export APPTAINER_BIND="/run,/ptmp,/scratch,/tmp,/opt/ohpc,${HOME}"

time srun apptainer exec \
    --bind "${PWD}:/workspace" \
    --bind "/ptmp/lbickerstaff/GLARE-W-data-raw-face-videos:/data:ro" \
    GLARE-video-timestamp-extractor.sif \
    /app/.venv/bin/python /workspace/extract_video_timestamps.py \
    --input /data/300 \
    --output-folder /workspace/exports/test-300-transition \
    --recursive \
    --test-start-frame 16050 \
    --test-duration-frames 200

exit 0
