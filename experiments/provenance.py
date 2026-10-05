"""Run provenance: git sha, source fingerprint and snapshot, every npz's run_meta and its writer."""

import functools
import hashlib
import os
import socket
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent  # this repo, not the launcher's cwd
SOURCE_TREES = ("beans", "experiments", "config")


@functools.cache
def git_sha():
    """Short beans commit, "-dirty" on uncommitted changes, "unknown" outside a git tree."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=REPO, stderr=subprocess.DEVNULL
        ).strip()[:7]
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, cwd=REPO, stderr=subprocess.DEVNULL
        ).strip()
        return f"{sha}-dirty" if dirty else sha
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def source_files():
    """Repo-relative names of every file that defines what ran, sorted."""
    return sorted(
        str(path.relative_to(REPO))
        for tree in SOURCE_TREES
        for path in (REPO / tree).rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )


@functools.cache
def source_hash():
    """Short content hash over source_files, the provenance key git_sha cannot be."""
    h = hashlib.sha256()
    for name in source_files():
        h.update(name.encode())
        h.update((REPO / name).read_bytes())
    return h.hexdigest()[:10]


def write_source_zip(run_dir):
    """Archive source_files into run_dir/source.zip, the same file list source_hash covers."""
    with zipfile.ZipFile(Path(run_dir) / "source.zip", "w", zipfile.ZIP_DEFLATED) as zipf:
        for name in source_files():
            zipf.write(REPO / name, name)


@functools.cache
def madspace_hash():
    """Source hash of the installed madspace build, "none" without one."""
    try:
        from madspace._source_hash import SOURCE_HASH
    except ImportError:
        return "none"
    return SOURCE_HASH[:10]


def run_meta(cfg, *, device, wall_s):
    """Which tree, which run, which arithmetic; the physics keys are the caller's."""
    return dict(
        beans_git_sha=git_sha(),
        beans_source_hash=source_hash(),
        madspace=madspace_hash(),
        host=socket.gethostname(),
        exp_name=cfg.exp_name,
        run_name=Path(cfg.run_dir).name,
        run_idx=cfg.run_idx,
        seed=cfg.seed,
        jobid=cfg.jobid,  # jobid=$SLURM_JOB_ID off the sbatch line, null on the laptop
        dtype=str(torch.get_default_dtype()).removeprefix("torch."),
        device=str(device),
        wall_s=round(wall_s, 1),
    )


def save_npz(out_dir, name, arrays):
    """np.savez the record as out_dir/name.npz, out_dir created if missing; returns the path."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.npz")
    np.savez(path, **arrays)
    return path
