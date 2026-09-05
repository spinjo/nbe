"""Chunked madspace calls and the n-body mapping."""

from __future__ import annotations

import torch
from madspace import TPropagatorMapping

MAX_ROWS = 131072  # bounds the madspace pool's footprint per call


def t_propagator_mapping(n_out):
    """The n_out-body final-state mapping; [0..n_out-2] is always a valid t-propagator chain."""
    return TPropagatorMapping(integration_order=list(range(n_out - 1)), invariant_power=0.7)


def row_chunks(n_rows):
    """Row slices for one madspace call; anything that outlives the loop body must be copied out,
    since madspace hands out views into a pool the next call recycles."""
    for lo in range(0, n_rows, MAX_ROWS):
        yield slice(lo, min(lo + MAX_ROWS, n_rows))


def map_forward(mapping, inputs):
    """(p (..., n_out, 4), det) for the final state in madspace's z-aligned frame."""
    momenta, dets = [], []
    for sl in row_chunks(inputs[0].shape[0]):
        out = mapping.map_forward([x[sl] for x in inputs])
        momenta.append(torch.stack(out[2:-1], dim=-2))  # stack copies out of the pool
        dets.append(out.det.clone())
    p = torch.cat(momenta)
    det = torch.cat(dets)

    # extreme e_cm yields non-finite dets; zero them
    return p, torch.where(torch.isfinite(det), det, 0.0)


def apply_function(fn, x, cond):
    """(M, D) plus an (M, K) condition -> (y (M, D), det (M,)) through a madspace FunctionModule."""
    ys, dets = [], []
    for sl in row_chunks(x.shape[0]):
        y, det = fn(x[sl], cond[sl])
        ys.append(y.clone())
        dets.append(det.clone())
    return torch.cat(ys), torch.cat(dets)
