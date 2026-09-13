"""madspace calls, copied out of its recycled pool, and the n-body mapping."""

from __future__ import annotations

import torch
from madspace import TPropagatorMapping


def t_propagator_mapping(n_out):
    """The n_out-body final-state mapping; [0..n_out-2] is always a valid t-propagator chain."""
    return TPropagatorMapping(integration_order=list(range(n_out - 1)), invariant_power=0.7)


def map_forward(mapping, inputs):
    """(p (..., n_out, 4), det) for the final state in madspace's z-aligned frame."""
    out = mapping.map_forward(inputs)
    p = torch.stack(out[2:-1], dim=-2)  # stack copies out of the pool
    det = out.det.clone()

    # extreme e_cm yields non-finite dets; zero them
    return p, torch.where(torch.isfinite(det), det, 0.0)


def apply_function(fn, x, cond):
    """(M, D) plus an (M, K) condition -> (y (M, D), det (M,)) through a madspace FunctionModule."""
    y, det = fn(x, cond)
    return y.clone(), det.clone()
