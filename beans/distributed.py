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


def is_master() -> bool:
    return dist.get_rank() == 0 if is_initialized() else True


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


def _payload_device(device):
    # fallback for callers with no tensor of their own: the current default device
    return torch.empty(0).device if device is None else device


def broadcast_int(value: int, src: int = 0, device=None) -> int:
    """Broadcast a python int from ``src``; returns ``value`` unchanged if not distributed.

    device: where to stage the payload -- pass the rank's own device (NCCL cannot broadcast a CPU
    tensor), e.g. off a tensor the caller already owns."""
    if not is_initialized():
        return value
    t = torch.tensor(int(value), dtype=torch.long, device=_payload_device(device))
    dist.broadcast(t, src=src)
    return int(t.item())


def broadcast_floats(values, src: int = 0, device=None):
    """Broadcast a list of python floats from ``src`` as ONE tensor (batched -- avoids N separate
    collective calls). Returns a new list, or ``list(values)`` unchanged if not distributed.
    `device` as in broadcast_int."""
    if not is_initialized():
        return list(values)
    t = torch.tensor(list(values), dtype=torch.float64, device=_payload_device(device))
    dist.broadcast(t, src=src)
    return t.tolist()


def broadcast_module_(modules, src: int = 0):
    """Broadcast every parameter of ``modules`` from ``src`` in-place (no-op if not distributed).

    ``modules`` is a single Module (e.g. a ModuleList, whose ``.parameters()`` recurses) or a list of
    Modules. Buffers are deterministic constants here, so params-only is sufficient. The iteration
    order is identical across ranks (modules are built identically), so the broadcasts line up.

    Coalesced into ONE collective per dtype/device group, for the same reason broadcast_floats is
    batched: this runs twice per Picard iteration and is the hottest collective in the march."""
    if not is_initialized():
        return modules
    mods = modules if isinstance(modules, (list, tuple)) else [modules]
    params = [p for m in mods for p in m.parameters()]
    if not params:
        return modules
    groups = {}
    for p in params:
        groups.setdefault((p.data.dtype, p.data.device), []).append(p)
    for group in groups.values():
        flat = torch._utils._flatten_dense_tensors([p.data for p in group])
        dist.broadcast(flat, src=src)
        for p, new in zip(
            group, torch._utils._unflatten_dense_tensors(flat, [p.data for p in group]), strict=True
        ):
            p.data.copy_(new)
    return modules
