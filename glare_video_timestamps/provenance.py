"""Identify extractor releases, local source changes and artifact integrity."""

import hashlib
import importlib.metadata
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .performance import resource_metadata


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path):
    """Return a streaming SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(root, *arguments):
    """Return stdout from a read-only Git query, or None when unavailable."""
    try:
        result = subprocess.run(["git", "-C", str(root), *arguments],
                                capture_output=True, check=False, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def get_provenance(root=PROJECT_ROOT):
    """Return version/tag/commit, lock hash, and a fingerprint of current source.

    Published research exports can require a clean, version-tagged, locked Git
    checkout. Installed wheels still report package version and source hashes,
    but do not claim a verified repository release when Git data are absent.
    """
    root = Path(root)
    top = git(root, "rev-parse", "--show-toplevel")
    own_checkout = top is not None and Path(top.decode().strip()).resolve() == root.resolve()
    revision = git(root, "rev-parse", "HEAD") if own_checkout else None
    commit = revision.decode().strip() if revision else None
    status = git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all") if own_checkout else None
    dirty = bool(status) if status is not None else None
    tags_bytes = git(root, "tag", "--points-at", "HEAD") if commit else None
    tags = sorted((tags_bytes or b"").decode().splitlines())
    version_tag = next((tag for tag in tags if tag in {__version__, f"v{__version__}"}), None)
    lock = root / "uv.lock"
    lock_hash = sha256_file(lock) if lock.is_file() else None
    source_hashes = {}
    for path in sorted((root / "glare_video_timestamps").glob("*.py")):
        source_hashes[path.relative_to(root).as_posix()] = sha256_file(path)
    for name in ("extract_video_timestamps.py", "pyproject.toml"):
        path = root / name
        if path.is_file():
            source_hashes[name] = sha256_file(path)
    digest = hashlib.sha256()
    digest.update((commit or "no-git").encode())
    for name, value in source_hashes.items():
        digest.update(f"{name}:{value}".encode())
    if dirty:
        digest.update(status)
        digest.update(git(root, "diff", "--binary", "HEAD", "--") or b"")
        untracked = git(root, "ls-files", "--others", "--exclude-standard", "-z") or b""
        for name in sorted(filter(None, untracked.split(b"\0"))):
            path = root / name.decode()
            digest.update(name)
            if path.is_file():
                digest.update(sha256_file(path).encode())
    fingerprint = f"git:{commit}" if commit and dirty is False else f"sha256:{digest.hexdigest()}"
    is_release = bool(commit and dirty is False and version_tag and lock_hash)
    release_id = version_tag if is_release else f"{__version__}+{commit[:12] if commit else 'archive'}"
    if dirty:
        release_id += f".dirty.{digest.hexdigest()[:12]}"
    return {
        "version": __version__, "release_id": release_id, "is_release": is_release,
        "git_commit": commit, "git_tags": tags, "version_tag": version_tag,
        "working_tree_dirty": dirty, "source_fingerprint": fingerprint,
        "uv_lock_sha256": lock_hash, "source_hashes": source_hashes,
    }


def require_release(provenance):
    """Refuse final exports unless a clean locked version-tagged checkout exists."""
    if not provenance.get("is_release"):
        raise RuntimeError(
            "A verified release is required: use a clean Git checkout with uv.lock "
            f"and HEAD tagged v{__version__}. The current source can be used for "
            "development without --require-release."
        )


def runtime_metadata():
    """Return relevant installed package and compute-environment versions."""
    versions = {}
    for name in ("numpy", "opencv-contrib-python", "paddleocr", "paddlepaddle", "paddlepaddle-gpu", "paddlex"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "system": platform.system(),
            "release": platform.release(), "machine": platform.machine(),
            "packages": versions, "resources": resource_metadata()}


def utc_now():
    """Return an ISO UTC creation time."""
    return datetime.now(timezone.utc).isoformat()
