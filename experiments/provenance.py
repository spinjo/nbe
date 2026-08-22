"""Run provenance (git_sha, run_meta for every npz) and species-spec wiring onto particle cfg."""

import functools
import subprocess
from pathlib import Path

import torch


@functools.cache
def git_sha():
    """Short beans commit with a "-dirty" suffix when the tree has uncommitted changes, "unknown"
    outside a git tree. Provenance for the paper npz meta; source.zip is the authoritative record.

    Cached: names the tree the process started on, not the tree at npz-write time."""
    repo = Path(__file__).resolve().parent.parent  # this repo, not the launcher's cwd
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
        exp_name=cfg.exp_name,
        run_name=Path(cfg.run_dir).name,
        run_idx=cfg.run_idx,
        seed=cfg.seed,
        dtype=str(torch.get_default_dtype()).removeprefix("torch."),
        device=str(device),
        wall_s=round(wall_s, 1),
    )
