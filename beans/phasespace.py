"""Everything that talks to madspace directly: context, call discipline, n-body mapping."""

from __future__ import annotations

import contextlib

import torch
from madspace import (
    TPropagatorMapping,
    default_context,
    default_cuda_context,
    stream,
)

MAX_ROWS = 131072  # per-call row cap: bounds the madspace pool's footprint per call


def context(device: torch.device):
    """The madspace Context for `device` (one per backend; Flows in one need unique prefixes)."""
    if device.type == "cuda":
        return default_cuda_context()
    return default_context()


def t_propagator_mapping(n_out):
    """The n_out-body final-state mapping; [0..n_out-2] is always a valid t-propagator chain."""
    return TPropagatorMapping(integration_order=list(range(n_out - 1)), invariant_power=0.7)


@contextlib.contextmanager
def on_caller_stream(device):
    """Run the madspace calls in the block on the CALLER's cuda stream.

    madspace otherwise runs on streams of its own and ends every call with a cudaStreamSynchronize,
    which blocks the host until the GPU has drained.  Its streams are blocking ones, so the ordering
    against torch's stream is what the hardware does either way and only the host wait is bought
    back -- the outputs still have to be cloned inside the loop, and the wall clock does not move on
    a GPU-bound step.  Do NOT hand this a side stream unless every madspace output is dropped before
    it dies."""
    if device.type != "cuda":
        yield
        return
    with stream(torch.cuda.current_stream(device).cuda_stream):
        yield


def row_chunks(n_rows):
    """Row slices for one madspace call; the caller MUST clone every output inside the loop body,
    since madspace hands out views into a pool the next call recycles."""
    for lo in range(0, n_rows, MAX_ROWS):
        yield slice(lo, min(lo + MAX_ROWS, n_rows))


def map_forward(mapping, inputs, device):
    """(p (..., n_out, 4), det) from a t-propagator mapping; outputs cloned per `row_chunks`."""
    chunks = []
    with on_caller_stream(device):
        for sl in row_chunks(inputs[0].shape[0]):
            out = mapping.map_forward([x[sl] for x in inputs])
            chunks.append(([p.clone() for p in out[:-1]], out.det.clone()))
    p = torch.stack([torch.cat(legs) for legs in zip(*(c[0] for c in chunks), strict=True)], dim=-2)
    det_madspace = torch.cat([c[1] for c in chunks])

    # extreme e_cm yields unphysical nonzero values; zero them
    det = torch.where(torch.isfinite(det_madspace), det_madspace, 0.0)
    return p, det


def apply_function(fn, x, cond=None):
    """(M, D) [+ (M, K) condition] -> (y (M, D), det (M,)) through a madspace FunctionModule."""
    rows = []
    with on_caller_stream(x.device):
        for sl in row_chunks(x.shape[0]):
            y, det = fn(x[sl]) if cond is None else fn(x[sl], cond[sl])
            rows.append((y.clone(), det.clone()))
    return torch.cat([y for y, _ in rows]), torch.cat([d for _, d in rows])
