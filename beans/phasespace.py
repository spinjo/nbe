"""Everything that talks to the madspace library directly: its context, its call discipline, and the
n-body phase-space mapping.

`beans.bath` (phase space) and `beans.madnis` (the flow) both go through here, so the ownership and
sync rules below are stated once.
"""

from __future__ import annotations

import torch
from madspace import (
    TPropagatorMapping,
    default_context,
    default_cuda_context,
    set_thread_count,
)

MAX_ROWS = 131072  # per-call row cap: bounds the madspace pool's footprint per call

_INVARIANT_POWER = 0.7  # t-propagator invariant sampling exponent; one value for every process here


def context(device: torch.device):
    """The madspace Context for `device` (one per backend; two Flows may not share a prefix in one)."""
    if device.type == "cuda":
        return default_cuda_context()
    # madspace 0.1.2's multi-threaded CPU backward drops gradient contributions at fan-out locals
    # (fixed upstream, unreleased): the flow loss trains on ~130%-wrong gradients at D>=3 unless the
    # runtime is serial. Drop this once a fixed release is installed.
    set_thread_count(1)
    return default_context()


def t_propagator_mapping(n_out):
    """The n_out-body final-state mapping; [0..n_out-2] is always a valid t-propagator chain."""
    return TPropagatorMapping(
        integration_order=list(range(n_out - 1)), invariant_power=_INVARIANT_POWER
    )


def row_chunks(n_rows, device):
    """Row slices for one logical madspace call, carrying the ownership/sync discipline every
    madspace call site MUST follow (scan26 postmortem). madspace's outputs are views into its
    internal memory pool, and the NEXT madspace call resets/reuses that pool -- so the caller must
    queue a torch-side clone() of every output inside the loop body, before advancing. This
    generator then (a) host-syncs torch's current stream before the first chunk so the inputs
    exist, and (b) device-syncs after every chunk so the clones have materialized before the next
    call recycles the memory they read (torch's current-stream sync alone does not cover madspace's
    own streams). Returning un-cloned madspace tensors is how scan26 died: the consumers raced the
    following call's pool reuse (cudaErrorIllegalAddress at the next sync).

    The per-chunk sync guards a SECOND hazard its placement makes easy to miss: releasing the last
    python reference to a madspace output frees that storage host-side immediately, with no
    ordering against a clone torch has merely ENQUEUED. So it must stay BETWEEN the caller's
    clone() and the rebinding of the output names on the next iteration -- moving it, or eliding it
    because the loop usually has one chunk, is enough to bring the crash back."""
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.cuda.current_stream(device).synchronize()
    for lo in range(0, n_rows, MAX_ROWS):
        yield slice(lo, min(lo + MAX_ROWS, n_rows))
        if on_cuda:
            torch.cuda.synchronize(device)


def map_forward(mapping, inputs, device):
    """(p (..., n_out, 4), det) from a t-propagator mapping; every output cloned per `row_chunks`."""
    chunks = []
    for sl in row_chunks(inputs[0].shape[0], device):
        p_list_c, det_c = mapping.map_forward([x[sl] for x in inputs])
        chunks.append(([p.clone() for p in p_list_c], det_c.clone()))
    if len(chunks) == 1:
        p_list, det_madspace = chunks[0]
    else:
        p_list = [torch.cat(legs) for legs in zip(*(c[0] for c in chunks), strict=True)]
        det_madspace = torch.cat([c[1] for c in chunks])
    p = torch.stack(p_list, dim=-2)

    # extreme e_cm yields unphysical nonzero values; zero them
    det = torch.where(torch.isfinite(det_madspace), det_madspace, torch.zeros_like(det_madspace))
    return p, det


def apply_function(fn, x, cond=None):
    """(M, D) [+ (M, K) condition] -> (y (M, D), det (M,)) through a madspace FunctionModule."""
    rows = []
    for sl in row_chunks(x.shape[0], x.device):
        y, det = fn(x[sl]) if cond is None else fn(x[sl], cond[sl])
        rows.append((y.clone(), det.clone()))
    if len(rows) == 1:
        return rows[0]
    return torch.cat([y for y, _ in rows]), torch.cat([d for _, d in rows])
