"""Fermion-focused coverage for LearnedParticle / EquilibriumParticle (particle.py) and the
stepper pins. Boson corners are kept alongside so shared-code regressions surface here too."""

import warnings
from functools import partial

import pytest
import torch

from beans.mlp import MLP
from beans.particle import EquilibriumParticle, LearnedParticle


def _equi_moments(mass, T, mu, nlag, quadrature="adaptive"):
    p = EquilibriumParticle(
        mass=mass, is_boson=False, temperature=T, dofs=1, num_quad=nlag, quadrature=quadrature
    )
    Tt = torch.tensor([[T]], dtype=torch.float64)
    mut = torch.tensor([[mu]], dtype=torch.float64)
    mst = torch.tensor([[mass]], dtype=torch.float64)
    return p, p._get_equi_moments(temperature=Tt, chemical_potential=mut, mass=mst)


GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)
TINY_MLP = partial(MLP, hidden_channels=8, hidden_layers=2, activation="tanh")


def _mlp_particle(n_dist=6, mass=0.5, is_boson=True, condition_dim=1, seed=0, **kwargs):
    # condition_dim>0 MLP: distinct condition rows -> distinct per-row params, so a wrong batch/sample pairing
    # cannot hide behind identical rows.
    torch.manual_seed(seed)
    return LearnedParticle(
        net=TINY_MLP,
        condition_dim=condition_dim,
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
        **kwargs,
    )


# --- 1-D input pairs diagonally (each y_i at its own control point) for both statistics ------


@pytest.mark.parametrize("is_boson", [True, False])
def test_get_f_and_log_prob_1d_are_diagonal(is_boson):
    p = _mlp_particle(is_boson=is_boson, condition_dim=1, seed=1)
    B = 16
    condition = torch.linspace(-1.0, 1.0, B).unsqueeze(-1)  # distinct rows
    p.prepare(condition)
    y = torch.linspace(0.1, 5.0, B)

    f_1d = p.get_f(y)
    lp_1d = p.get_log_prob(y)
    assert f_1d.shape == (B,)
    assert lp_1d.shape == (B,)

    # row-wise reference: (B, 1) input evaluates row i at its own y_i -> the diagonal
    f_ref = p.get_f(y.unsqueeze(-1)).squeeze(-1)
    lp_ref = p.get_log_prob(y.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(f_1d, f_ref)
    torch.testing.assert_close(lp_1d, lp_ref)


@pytest.mark.parametrize("is_boson", [True, False])
def test_get_log_prob_b1_matches_2d(is_boson):
    # flow-trainer contract: prepared at one control point (B=1), a 1-D (n,) query returns (n,).
    p = _mlp_particle(is_boson=is_boson, condition_dim=1, seed=2)
    p.prepare(torch.zeros(1, 1))
    y = torch.linspace(0.1, 5.0, 20)
    lp = p.get_log_prob(y)
    assert lp.shape == (20,)
    torch.testing.assert_close(lp, p.get_log_prob(y.unsqueeze(0)).squeeze(0))


# --- fractional sampling factors don't crash the sample() count math ------------------------


@pytest.mark.parametrize("is_boson", [True, False])
def test_learned_sample_fractional_factor(is_boson):
    p = _mlp_particle(is_boson=is_boson, condition_dim=0, pauli_oversample=2.5, seed=3)
    p.prepare(torch.zeros(1, 0))
    y, _ = p.sample(nsamples=17)
    assert y.shape == (1, 17)


@pytest.mark.parametrize("is_boson", [True, False])
def test_equilibrium_sample_fractional_factor(is_boson):
    torch.manual_seed(4)
    p = EquilibriumParticle(
        mass=0.5,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        n_dist=20,
        envelope_oversample=2.5,
        pauli_oversample=1.5,
    )
    p.prepare(torch.zeros(1, 0))
    y, _ = p.sample(nsamples=17)
    assert y.shape == (1, 17)


# --- degenerate fermion (mu-m)/T -- quadrature escalation + warnings ------------------------


def test_degenerate_fermion_escalates_and_warns():
    """Above (mu-m)/T = 6 the 16-node moment quadrature auto-escalates to 128 nodes and warns; the
    escalated moments match an explicit 128-node reference. (laggauss: the escalation guard exists for
    the Laguerre branch, where the Fermi surface sits off the exp(-zeta) node support.)"""
    torch.set_default_dtype(torch.float64)
    mass, T, deg = 1.0, 1.0, 10.0
    mu = mass + deg * T
    with pytest.warns(UserWarning, match="Degenerate fermion"):
        _, m16 = _equi_moments(mass, T, mu, 16, "laggauss")  # 16 -> auto-escalates internally
    _, m128 = _equi_moments(mass, T, mu, 128, "laggauss")
    for a, b in zip(m16, m128, strict=True):
        torch.testing.assert_close(a, b)


def test_below_threshold_no_escalation():
    """Below the threshold the configured node count is used and no warning fires (moments differ
    from the escalated reference, confirming 16 nodes were actually used)."""
    torch.set_default_dtype(torch.float64)
    mass, T, deg = 1.0, 1.0, 2.0  # deg < 6
    mu = mass + deg * T
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning -> test failure
        _, m16 = _equi_moments(mass, T, mu, 16, "laggauss")
    _, m128 = _equi_moments(mass, T, mu, 128, "laggauss")
    # 16 vs 128 must actually differ here (else the escalation guard would be untested). laggauss
    # pinned: adaptive at m/T=1 now picks hermgauss (mT_crit=0.1), where 16 nodes already ~= 128.
    assert abs(float(m16[1] / m128[1]) - 1.0) > 1e-5


def test_degenerate_learned_fermion_sample_warns():
    """LearnedParticle.sample warns when the mean Pauli acceptance (norm) collapses -- driven by a
    large forced eta so f -> 1."""
    torch.set_default_dtype(torch.float64)
    p = _mlp_particle(is_boson=False, condition_dim=0, mass=0.2, seed=7)
    p.prepare(torch.zeros(1, 0))
    p.shift_corr(15.0)  # force a huge eta scale -> f_bare >> 1 -> tiny acceptance norm
    p.prepare(torch.zeros(1, 0))
    assert float(p.norm.detach().min()) < 1.0 / (p.pauli_oversample * 200)
    # the warning precedes the documented rejection-sampling exhaustion it exists to pre-explain
    with pytest.warns(UserWarning, match="degenerate occupancy"):
        with pytest.raises(RuntimeError, match="acceptance probability is ~0"):
            p.sample(nsamples=4)
