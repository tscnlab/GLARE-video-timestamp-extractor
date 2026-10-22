"""Lightweight wall-clock profiling and best-effort compute metadata.

Only processing time is measured here, never video duration. Diagnostics do not
alter extraction settings and require no optional monitoring dependencies.
"""

import os
import platform
import re
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


STAGES = (
    "input_hashing", "custom_model_hashing", "export_reuse_check",
    "decoder_setup_and_seek", "model_acquisition", "model_artifact_hashing",
    "video_decoding", "preprocessing_and_lamp_measurement", "ocr_inference",
    "observation_parsing_and_writing", "timestamp_validation",
    "ocr_retry_preprocessing", "ocr_retry_inference",
    "lamp_measurement_loading", "lamp_detection", "final_csv_writing",
    "qc_writing", "output_hashing",
)
ENVIRONMENT_KEYS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES", "CUDA_VISIBLE_DEVICES",
    "SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_JOB_PARTITION", "SLURM_NTASKS",
    "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "SLURM_JOB_CPUS_PER_NODE",
    "SLURM_CPU_BIND", "SLURM_CPU_BIND_LIST", "SLURM_CPU_BIND_TYPE", "SLURM_CPU_BIND_VERBOSE",
    "SLURM_THREADS_PER_CORE", "GLARE_BENCHMARK_STORAGE_LABEL",
)


def frames_per_second(frames, seconds):
    """Return processing throughput, or None when no timed frames exist."""
    return frames / seconds if frames and seconds > 0 else None


def cpu_model():
    """Return a CPU model on Linux/macOS/Windows, or None if unavailable."""
    try:
        if platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                    capture_output=True, text=True, timeout=2, check=False)
            if result.returncode == 0:
                return result.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or None


def resource_metadata():
    """Return CPU availability, selected settings and optional container identity.

    Affinity is the process's allowed logical CPU set, not its observed usage.
    Environment values are an allowlist; no full environment or source paths
    are saved. The runner may supply a precomputed SIF hash to avoid repeatedly
    hashing a large image inside each per-video extraction.
    """
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    container = os.environ.get("APPTAINER_CONTAINER") or os.environ.get("SINGULARITY_CONTAINER")
    digest = os.environ.get("GLARE_CONTAINER_SHA256", "")
    return {
        "cpu_model": cpu_model(), "logical_cpu_count": os.cpu_count(),
        "cpu_affinity": affinity,
        "allowed_logical_cpu_count": len(affinity) if affinity is not None else None,
        "environment": {key: os.environ[key] for key in ENVIRONMENT_KEYS if key in os.environ},
        "container_image": Path(container).name if container else None,
        "container_sha256": digest.lower() if re.fullmatch(r"[0-9a-fA-F]{64}", digest) else None,
    }


def recognizer_metadata(recognizer):
    """Return exposed scalar backend settings without importing/loading Paddle.

    PaddleOCR currently exposes these via a private options dictionary. Treat
    this as best-effort diagnostics, not a stable API or a measured thread count.
    Custom recognizers or future backends may return no options.
    """
    options = getattr(recognizer, "_common_args", {})
    keys = ("device", "engine", "cpu_threads", "enable_mkldnn", "enable_hpi",
            "use_tensorrt", "use_pptrt", "precision", "pptrt_precision", "enable_cinn")
    result = {key: options[key] for key in keys if isinstance(options, dict) and key in options
              and isinstance(options[key], (str, int, float, bool, type(None)))}
    predictor = getattr(recognizer, "paddlex_predictor", None)
    resolved = getattr(getattr(predictor, "runner", None), "_config", {})
    if isinstance(resolved, dict):
        # The requested MKL-DNN flag can fall back to plain Paddle. Record the
        # resolved backend mode when exposed, without claiming it was enabled.
        for key in ("run_mode", "cpu_threads"):
            value = resolved.get(key)
            if isinstance(value, (str, int)):
                result[f"resolved_{key}"] = value
    return result


def peak_rss_bytes():
    """Return process-lifetime peak resident memory, or None when unsupported."""
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value if platform.system() == "Darwin" else value * 1024
    except (ImportError, OSError, ValueError):
        return None


class PerformanceRecorder:
    """Accumulate non-overlapping stage times and first/subsequent OCR batches."""

    def __init__(self):
        """Start wall/process CPU clocks and initialize bounded-size counters."""
        self.started = time.perf_counter()
        self.cpu_started = time.process_time()
        self.stages = dict.fromkeys(STAGES, 0.0)
        self.first_batch = None
        self.batch_count = 0
        self.subsequent_frames = 0
        self.subsequent_seconds = 0.0

    @contextmanager
    def measure(self, stage):
        """Accumulate one named stage; callers must not nest measured stages."""
        started = time.perf_counter()
        try:
            yield
        finally:
            self.stages[stage] += time.perf_counter() - started

    def prediction(self, frames, seconds):
        """Record one fully consumed prediction batch, including a partial tail."""
        self.stages["ocr_inference"] += seconds
        self.batch_count += 1
        if self.first_batch is None:
            self.first_batch = {"frame_count": frames, "wall_seconds": seconds}
        else:
            self.subsequent_frames += frames
            self.subsequent_seconds += seconds

    def snapshot(self, frame_count):
        """Return JSON-safe timings before manifest publication and cleanup.

        CPU time includes native threads in this process, not child processes.
        Peak RSS is process-lifetime, so it is not an incremental per-video peak.
        The batch runner separately times the complete extract_video call.
        """
        wall = time.perf_counter() - self.started
        cpu = time.process_time() - self.cpu_started
        return {
            "wall_seconds_before_publication": wall,
            "process_cpu_seconds_before_publication": cpu,
            "mean_process_cpu_cores_before_publication": cpu / wall if wall > 0 else None,
            "process_lifetime_peak_rss_bytes": peak_rss_bytes(),
            "stage_wall_seconds": dict(self.stages),
            "other_wall_seconds": max(0.0, wall - sum(self.stages.values())),
            "ocr_batches": {
                "batch_count": self.batch_count, "first_batch": self.first_batch,
                "subsequent_frame_count": self.subsequent_frames,
                "subsequent_wall_seconds": self.subsequent_seconds,
                "subsequent_frames_per_second": frames_per_second(self.subsequent_frames, self.subsequent_seconds),
            },
            "ocr_frames_per_second": frames_per_second(frame_count, self.stages["ocr_inference"]),
        }
