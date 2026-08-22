"""Everything that talks to madspace directly: context, call discipline, n-body mapping."""

from __future__ import annotations

import torch
from madspace import (
    TPropagatorMapping,
    default_context,
    default_cuda_context,
    set_thread_count,
)

MAX_ROWS = 131072  # per-call row cap: bounds the madspace pool's footprint per call


def context(device: torch.device):
    """The madspace Context for `device` (one per backend; Flows in one need unique prefixes)."""
    if device.type == "cuda":
        return default_cuda_context()
    # madspace 0.1.2's multi-threaded CPU backward drops gradient contributions at fan-out locals
    # (fixed upstream, unreleased): the flow loss trains on ~130%-wrong gradients at D>=3 unless the
    # runtime is serial. Drop this once a fixed release is installed.
    set_thread_count(1)
    return default_context()


def t_propagator_mapping(n_out):
    """The n_out-body final-state mapping; [0..n_out-2] is always a valid t-propagator chain."""
    return TPropagatorMapping(integration_order=list(range(n_out - 1)), invariant_power=0.7)


def row_chunks(n_rows, device):
    """Row slices for one madspace call; the caller MUST clone every output inside the loop body,
    since madspace hands out views into a pool the next call recycles."""
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.cuda.current_stream(device).synchronize()
    for lo in range(0, n_rows, MAX_ROWS):
        yield slice(lo, min(lo + MAX_ROWS, n_rows))
        if on_cuda:  # must stay between the caller's clone() and the next iteration
            torch.cuda.synchronize(device)


def map_forward(mapping, inputs, device):
    """(p (..., n_out, 4), det) from a t-propagator mapping; outputs cloned per `row_chunks`."""
    chunks = []
    for sl in row_chunks(inputs[0].shape[0], device):
        p_list_c, det_c = mapping.map_forward([x[sl] for x in inputs])
        chunks.append(([p.clone() for p in p_list_c], det_c.clone()))
    p = torch.stack([torch.cat(legs) for legs in zip(*(c[0] for c in chunks), strict=True)], dim=-2)
    det_madspace = torch.cat([c[1] for c in chunks])

    # extreme e_cm yields unphysical nonzero values; zero them
    det = torch.where(torch.isfinite(det_madspace), det_madspace, 0.0)
    return p, det


def apply_function(fn, x, cond=None):
    """(M, D) [+ (M, K) condition] -> (y (M, D), det (M,)) through a madspace FunctionModule."""
    rows = []
    for sl in row_chunks(x.shape[0], x.device):
        y, det = fn(x[sl]) if cond is None else fn(x[sl], cond[sl])
        rows.append((y.clone(), det.clone()))
    return torch.cat([y for y, _ in rows]), torch.cat([d for _, d in rows])
