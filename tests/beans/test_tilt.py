"""The tilt: the measure g_p(y) = y^2*E^(p-1)*f, p in {0,1,2} for g_measure eta/number/energy."""

import math

import pytest
import torch

from beans.particle import EquilibriumParticle, LearnedParticle

from ..conftest import GEN_KWARGS, equilibrium_at_mu


def _learned(mass, statistics, g_measure="number", temperature=1.3, n_dist=8, seed=0, **kw):
    torch.manual_seed(seed)
    p = LearnedParticle(
        condition_dim=0,
        mass=mass,
        statistics=statistics,
        temperature=temperature,
        dofs=1,
        g_measure=g_measure,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
        **kw,
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, 0))
    return p


def _equi(mass, statistics, g_measure="number", temperature=1.3, mu=0.0, seed=0, **kw):
    torch.manual_seed(seed)
    kw.update(
        mass=mass, statistics=statistics, temperature=temperature, dofs=2, g_measure=g_measure
    )
    p = equilibrium_at_mu(mu, **kw) if mu else EquilibriumParticle(**kw)
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, 0))
    return p


@pytest.mark.parametrize(
    "ctor,mass,statistics,measure,mu",
    [
        (_learned, 2.0, "bose", "number", 0.0),
        (_learned, 1.5, "fermi", "energy", 0.0),
        (_equi, 3.0, "bose", "number", 0.0),
        (_equi, 2.0, "fermi", "number", 0.5),
        (_learned, 1.5, "boltzmann", "energy", 0.0),
        (_equi, 2.0, "boltzmann", "energy", 2.5),
    ],
)
@torch.no_grad()
def test_sample_outer_zero_variance(ctor, mass, statistics, measure, mu):
    """q_p is exactly proportional to g_p, so g_p/q_p is constant up to fp64 round-off."""
    kw = dict(mu=mu) if mu else {}
    p = ctor(mass, statistics, g_measure=measure, seed=1, **kw)
    y, lq = p.sample_outer(5_000)
    y = y.reshape(-1)
    r = (p.g_weight(y) * p.get_f(y)).reshape(-1) / lq.reshape(-1).exp()
    assert float(r.std() / r.mean()) < 1e-9


@torch.no_grad()
def _energy_moment_ratio(p, sampler, N):
    # (mean, se) of E g/q over real draws, relative to the analytic moment 2 pi^2 e / dofs
    e_ana = float(p.get_energy_density().reshape(-1)[0]) * 2 * math.pi**2 / p.dofs
    y, lq = sampler(N)
    y, q = y.reshape(-1), lq.reshape(-1).exp()
    ee = p.get_energy(y).reshape(-1) * (y**2 * p.get_f(y)).reshape(-1) / q
    return float(ee.mean()) / e_ana, float(ee.std() / math.sqrt(N)) / e_ana


@pytest.mark.parametrize(
    "mass,mu,statistics,measure",
    [
        (0.13, 0.0, "bose", "number"),
        (1.3, 0.65, "fermi", "energy"),
        (1.3, 1.9, "boltzmann", "energy"),
    ],
)
def test_equilibrium_massive_sampler_law(mass, mu, statistics, measure):
    """Real draws from sample and sample_outer reproduce the analytic energy moment."""
    # the boson case redraws its k-categorical on rejection, the acceptance-bias hazard
    p = _equi(mass, statistics, mu=mu, g_measure=measure, seed=1)
    for sampler in (p.sample, p.sample_outer):
        r, se = _energy_moment_ratio(p, sampler, 40_000)
        assert abs(r - 1) < 6 * se + 1e-9, f"{sampler.__name__}: {r:.5f} +- {se:.5f}"
