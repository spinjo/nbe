"""The mixture.npz export of experiments/phi4/experiment.py."""

import json

import numpy as np
import torch

from experiments.phi4.experiment import export_mixture, f_components

from ..conftest import direct_particle


def test_f_components_sum_to_get_f_for_both_statistics():
    """The per-component split is exact: f_bare is linear in the mixture, and the fermion Pauli
    factor 1/(1+f_bare) is a shared scalar per y, so the components sum to get_f in both cases."""
    torch.manual_seed(0)
    y = torch.logspace(-2, 2, 64)
    for is_boson in (True, False):
        for mass in (0.0, 1.0):
            p = direct_particle(mass=mass, is_boson=is_boson)
            p.set_logx(0.0)
            p.prepare(torch.zeros(1, p.condition_dim))
            comps = f_components(p, y.unsqueeze(0))
            assert comps.shape == (1, len(y), 8)
            assert torch.allclose(comps.sum(-1), p.get_f(y.unsqueeze(0)), rtol=1e-12)


def test_export_mixture_arrays_are_self_consistent():
    """mixture.npz contract: g_components rows sum to g_learned, the components are weight-sorted,
    and meta round-trips as JSON."""
    torch.manual_seed(0)
    y = torch.logspace(-2, 2, 32)
    p = direct_particle(is_boson=False, mass=1.0)
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, p.condition_dim))

    out = export_mixture(p, y, meta={"run_name": "unit"})
    assert out["g_components"].shape == (8, len(y))
    assert np.allclose(out["g_components"].sum(0), out["g_learned"], rtol=1e-12)
    assert np.all(np.diff(out["weights"]) <= 0)  # descending weight
    meta = json.loads(out["meta"])
    assert meta["run_name"] == "unit"
