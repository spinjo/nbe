"""Run provenance (git_sha, the source fingerprint, run_meta for every npz) and species-spec
wiring onto particle cfg."""

import functools
import hashlib
import os
import socket
import subprocess
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent  # this repo, not the launcher's cwd
# config/ is in the hash since 2026-09-04: nbe1 was split into two rounds by an edit to
# config/neff_precision.yaml between two submissions that stamped the same source hash
SOURCE_TREES = ("beans", "experiments", "config")


@functools.cache
def git_sha():
    """Short beans commit with a "-dirty" suffix when the tree has uncommitted changes, "unknown"
    outside a git tree.

    Not a provenance key on its own: a dirty tree stamps the same "<sha>-dirty" whatever it
    contains. Use `source_hash`.

    Cached: names the tree the process started on, not the tree at npz-write time."""
    repo = REPO
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=repo, stderr=subprocess.DEVNULL
        ).strip()[:7]
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, cwd=repo, stderr=subprocess.DEVNULL
        ).strip()
        return f"{sha}-dirty" if dirty else sha
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def source_files():
    """(archive name, path) for every file that defines what ran, sorted, off the imported repo
    rather than cfg.base_dir (which is the launcher's cwd and need not be this tree).

    Archive names keep the tree prefix: flattening maps `beans/pretrain.py` and
    `experiments/pretrain.py` onto one name. `__pycache__` is excluded -- it is bytecode of the
    files already listed, and its mtimes move the hash without the source moving."""
    out = []
    for tree in SOURCE_TREES:
        for root, dirs, files in os.walk(REPO / tree):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for name in files:
                path = Path(root) / name
                out.append((str(path.relative_to(REPO)), path))
    return sorted(out)


@functools.cache
def source_hash():
    """Short content hash over `source_files`, the provenance key `git_sha` cannot be.

    Not a hash of source.zip: a zip also covers its members' mtimes. Two runs may be pooled iff
    this field agrees."""
    h = hashlib.sha256()
    for name, path in source_files():
        h.update(name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:10]


@functools.cache
def env_stamp():
    """What `source_hash` does not cover but has been shown to move a run: the madspace build (its
    own source fingerprint, 10 hex) and the node's core count next to the CPUs this process may use
    (madspace sizes its thread pool by the former, not the latter -- the nbe1 cuBLAS burst)."""
    try:
        from madspace._source_hash import SOURCE_HASH

        madspace = SOURCE_HASH[:10]
    except ImportError:
        madspace = "none"
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = -1
    return dict(madspace=madspace, cores=os.cpu_count() or -1, cpus=cpus)


SPECIES_KEYS = ("is_boson", "mass", "mass0", "dofs", "temperature")


def apply_species_spec(module_cfg, spec, **overrides):
    """Copy the physical species keys a model spec declares onto a particle module node, before
    init_particles instantiates it. `overrides` replace individual entries (phi4_n draws its own
    per-species temperature)."""
    values = {key: spec[key] for key in SPECIES_KEYS if key in spec}
    values.update(overrides)
    for key, value in values.items():
        module_cfg[key] = value
    return module_cfg


def run_meta(cfg, source, *, device, wall_s):
    """Provenance every beans-produced npz carries: which tree, which run, which arithmetic (see
    paper/README.md). The physics keys are the caller's."""
    return dict(
        source=source,
        beans_git_sha=git_sha(),
        beans_source_hash=source_hash(),  # what git_sha cannot say on a dirty tree
        **env_stamp(),
        host=socket.gethostname(),
        exp_name=cfg.exp_name,
        run_name=Path(cfg.run_dir).name,
        run_idx=cfg.run_idx,
        seed=cfg.seed,
        jobid=cfg.jobid,  # SLURM_JOB_ID from the sbatch line; None on the laptop
        dtype=str(torch.get_default_dtype()).removeprefix("torch."),
        device=str(device),
        wall_s=round(wall_s, 1),
    )
