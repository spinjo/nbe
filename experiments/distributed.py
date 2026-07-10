"""Tiny data-parallel helpers (mirrors project13/tagging-guide).

Every function is a no-op when ``torch.distributed`` is uninitialized, so the single-process path is
byte-identical to the pre-multi-GPU code. Used for the inner-MC-split of the collision integral (the
master rank still does the natural-gradient solve; see beans/ode/stepper.py)."""

import torch
import torch.distributed as dist


def is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if is_initialized() else 1


def get_rank() -> int:
    return dist.get_rank() if is_initialized() else 0


def is_master() -> bool:
    return get_rank() == 0


def all_reduce_sum_(tensor: torch.Tensor) -> torch.Tensor:
    """Sum ``tensor`` across ranks in-place. No-op if not distributed."""
    if is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def broadcast_(tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
    """Broadcast ``tensor`` from ``src`` in-place. No-op if not distributed."""
    if is_initialized():
        dist.broadcast(tensor, src=src)
    return tensor


def broadcast_int(value: int, src: int = 0) -> int:
    """Broadcast a python int from ``src``; returns ``value`` unchanged if not distributed."""
    if not is_initialized():
        return value
    t = torch.tensor(int(value), dtype=torch.long)
    dist.broadcast(t, src=src)
    return int(t.item())


def broadcast_float(value: float, src: int = 0) -> float:
    """Broadcast a python float from ``src``; returns ``value`` unchanged if not distributed."""
    if not is_initialized():
        return value
    t = torch.tensor(float(value), dtype=torch.float64)
    dist.broadcast(t, src=src)
    return float(t.item())


def broadcast_floats(values, src: int = 0):
    """Broadcast a list of python floats from ``src`` as ONE tensor (batched -- avoids N separate
    collective calls). Returns a new list, or ``list(values)`` unchanged if not distributed."""
    if not is_initialized():
        return list(values)
    t = torch.tensor(list(values), dtype=torch.float64)
    dist.broadcast(t, src=src)
    return t.tolist()


def broadcast_module_(modules, src: int = 0):
    """Broadcast every parameter of ``modules`` from ``src`` in-place (no-op if not distributed).

    ``modules`` is a single Module (e.g. a ModuleList, whose ``.parameters()`` recurses) or a list of
    Modules. Buffers are deterministic constants here, so params-only is sufficient. The iteration
    order is identical across ranks (modules are built identically), so the broadcasts line up."""
    if not is_initialized():
        return modules
    mods = modules if isinstance(modules, (list, tuple)) else [modules]
    for m in mods:
        for p in m.parameters():
            dist.broadcast(p.data, src=src)
    return modules
