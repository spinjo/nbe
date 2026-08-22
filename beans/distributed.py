"""Data-parallel helpers, every one a no-op when torch.distributed is uninitialized (see run.py)."""

import torch
import torch.distributed as dist


def is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if is_initialized() else 1


def is_master() -> bool:
    return dist.get_rank() == 0 if is_initialized() else True


def all_reduce_sum_(tensor: torch.Tensor) -> torch.Tensor:
    """Sum `tensor` across ranks in-place."""
    if is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def broadcast_(tensor: torch.Tensor) -> torch.Tensor:
    """Broadcast `tensor` from the master in-place."""
    if is_initialized():
        dist.broadcast(tensor, src=0)
    return tensor


def broadcast_list(values, device, dtype=torch.float64):
    """Broadcast python scalars from the master as ONE tensor; `device` must be the rank's own (NCCL
    cannot broadcast from host memory). Returns a new list."""
    if not is_initialized():
        return list(values)
    t = torch.tensor(list(values), dtype=dtype, device=device)
    dist.broadcast(t, src=0)
    return t.tolist()


def broadcast_module_(modules):
    """Broadcast every parameter of `modules` (one Module or a list) from the master in-place.

    Buffers are deterministic constants here, so params-only suffices, and the iteration order matches
    across ranks. Coalesced into ONE collective per dtype/device group: this runs twice per Picard
    iteration and is the hottest collective in the march."""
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
        dist.broadcast(flat, src=0)
        for p, new in zip(
            group, torch._utils._unflatten_dense_tensors(flat, [p.data for p in group]), strict=True
        ):
            p.data.copy_(new)
    return modules
