"""Data-parallel helpers, every one a no-op when torch.distributed is uninitialized (see run.py)."""

from collections.abc import Iterable

import torch
import torch.distributed as dist


def is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if is_initialized() else 1


def is_master() -> bool:
    return dist.get_rank() == 0 if is_initialized() else True


def all_reduce_sum_(tensor: torch.Tensor) -> torch.Tensor:
    if is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def broadcast_(tensor: torch.Tensor) -> torch.Tensor:
    if is_initialized():
        dist.broadcast(tensor, src=0)
    return tensor


def broadcast_list(values, device, dtype=torch.float64):
    """Broadcast python scalars from the master as one tensor, returning a new list. `device` must
    be the rank's own: NCCL cannot broadcast from host memory."""
    if not is_initialized():
        return list(values)
    t = torch.tensor(list(values), dtype=dtype, device=device)
    dist.broadcast(t, src=0)
    return t.tolist()


def broadcast_module_(modules: Iterable[torch.nn.Module]) -> None:
    """Broadcast every parameter of `modules` from the master in-place, coalesced into one
    collective. Buffers are deterministic constants here, so params-only suffices, and the
    iteration order matches across ranks."""
    if not is_initialized():
        return
    data = list({id(p): p.data for m in modules for p in m.parameters()}.values())
    if not data:  # every species non-learnable
        return
    flat = torch._utils._flatten_dense_tensors(data)
    dist.broadcast(flat, src=0)
    for old, new in zip(data, torch._utils._unflatten_dense_tensors(flat, data), strict=True):
        old.copy_(new)
