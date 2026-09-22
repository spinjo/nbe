"""beans/stratified.py: the inverse-CDF primitives, the bias-free contract and stratum tiling."""

import warnings
from functools import partial
from unittest.mock import patch

import pytest
import torch

from beans.particle import EquilibriumParticle, LearnedParticle
from beans.stratified import (
    DEFAULT_TOL,
    _mixture_log_pdf,
    _panel_integrate,
    _sample_weighted,
    _weighted_cdf_table,
    mixture_cdf,
    mixture_icdf,
    sample_stratified,
)

from ..conftest import GEN_KWARGS, TINY_MLP, direct_particle, equilibrium_at_mu


def _particle(
    mass=0.0, is_boson=True, n_dist=12, temperature=1.3, seed=0, Ns=1, g_measure="eta", **kwargs
):
    torch.manual_seed(seed)
    p = direct_particle(
        mass=mass,
        is_boson=is_boson,
        temperature=temperature,
        n_dist=n_dist,
        g_measure=g_measure,
        **kwargs,
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(Ns, 0))
    return p


_fermion_particle = partial(_particle, mass=0.3, is_boson=False, n_dist=10)


def _equi_particle(mass, is_boson, mu, Ns=1, n_dist=8, temperature=1.3, g_measure="eta"):
    kw = dict(
        mass=mass,
        is_boson=is_boson,
        temperature=temperature,
        dofs=2,
        g_measure=g_measure,
        n_dist=n_dist,
        num_quad=64,
    )
    p = equilibrium_at_mu(mu, **kw) if mu else EquilibriumParticle(**kw)
    p.set_logx(0.0)
    p.prepare(torch.zeros(Ns, 0))
    return p


def _z_of(p, y):
    """Invert the kinematic map y -> z = kin/T per row; mass and temperature may vary by row."""
    m = p.mass.reshape(-1, *([1] * (y.ndim - 1)))
    T = p.get_temperature().reshape(-1, *([1] * (y.ndim - 1)))
    E = (y**2 + m**2).sqrt()
    return (y**2 / (E + m)) / T


def _hetero_particle(spread, Ns=6, mass=0.0, is_boson=True, n_dist=12, seed=0, g_measure="eta"):
    """MLP-headed particle; spread > 0 makes the rows differ."""
    torch.manual_seed(seed)
    p = LearnedParticle(
        condition_dim=2,
        mass=mass,
        is_boson=is_boson,
        temperature=1.3,
        dofs=1,
        g_measure=g_measure,
        net=TINY_MLP,
        generator_kwargs=dict(GEN_KWARGS, n_dist=n_dist),
    )
    p.set_logx(0.0)
    p.prepare(spread * torch.randn(Ns, 2))
    return p


_fermion_hetero_particle = partial(_hetero_particle, mass=0.3, is_boson=False, n_dist=10)


def test_mixture_icdf_extreme_params_and_tails():
    """Newton converges inside the cap at the parameter bounds, with u at 1e-9 in both tails."""
    B, n = 24, 4
    torch.manual_seed(202)
    conc = torch.tensor([1.0, 5.0, 50.0, 500.0]).repeat(B, 1)
    rate = torch.tensor([0.01, 0.5, 5.0, 50.0]).repeat(B, 1)
    lw = torch.log_softmax(torch.randn(B, n), -1)
    u = torch.rand(B)
    u[:8] = 1e-9
    u[8:16] = 1 - 1e-9
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        z = mixture_icdf(lw, conc, rate, u, tol=1e-11)
    torch.testing.assert_close(mixture_cdf(lw, conc, rate, z), u, rtol=0, atol=1e-10)


def test_mixture_icdf_tail_relative_accuracy_and_iteration_budget():
    """The smaller tail mass is matched to relative tol out to u = 1e-12 and 1 - 1e-12, and a
    50-component mixture converges in a handful of Newton iterations."""
    from beans.generator import GammaMixture

    torch.manual_seed(7)
    mix = GammaMixture(n_dist=50, conc_mean=2, conc_std=5, rate_mean=1, rate_std=1)
    lw, c, r = (t.detach().double() for t in mix._unpack_params(0.5 * torch.randn(150)))
    B = 2048
    u = (torch.randperm(B).double() + torch.rand(B).double()) / B
    u[:4] = torch.tensor([1e-12, 1e-8, 1 - 1e-8, 1 - 1e-12], dtype=torch.float64)
    with patch("beans.stratified._mixture_log_pdf", wraps=_mixture_log_pdf) as pdf:
        z = mixture_icdf(lw, c, r, u, tol=1e-8)
    assert pdf.call_count <= 8  # one pdf evaluation per Newton iteration
    w = lw.exp()
    lower = (w * torch.special.gammainc(c, r * z.unsqueeze(-1))).sum(-1)
    upper = (w * torch.special.gammaincc(c, r * z.unsqueeze(-1))).sum(-1)
    lo = u < 0.5
    torch.testing.assert_close(lower[lo], u[lo], rtol=1e-7, atol=0)
    torch.testing.assert_close(upper[~lo], (1 - u)[~lo], rtol=1e-7, atol=0)


@pytest.mark.parametrize("mass", [0.0, 1.0])
def test_draw_follows_the_declared_law(mass):
    """The drawn y, mapped back through the law's own CDF, lands one point per 1/B stratum."""
    B = 256
    p = _particle(mass=mass)
    torch.manual_seed(7)
    y = sample_stratified(p, B, tol=1e-9)
    assert y.shape == (1, B)
    law = p.stratified_law()
    u = mixture_cdf(law.log_weights[0], law.conc[0], law.rate[0], _z_of(p, y).reshape(-1))
    strata = torch.floor(B * u).long().clamp(0, B - 1)
    assert torch.equal(strata.sort().values, torch.arange(B))


def test_hetero_slot_row_pairing_nsamples():
    """At nsamples > 1 every one of the B = Ns*nsamples slots inverts its own row's mixture and
    lands in exactly one stratum, pinning the repeat_interleave/reshape row-major alignment."""
    Ns, nsamples = 4, 8
    B = Ns * nsamples
    p = _hetero_particle(0.8, Ns=Ns)
    torch.manual_seed(2000)
    y = sample_stratified(p, nsamples, tol=1e-9)  # (Ns, nsamples)
    z = _z_of(p, y)
    lw, conc, rate = p.generator.mixture._unpack_params(p._state.gen_params)  # (Ns, n_dist)
    # a mispaired slot would land in an arbitrary stratum and break the one-per-stratum tiling
    u = mixture_cdf(lw.unsqueeze(1), conc.unsqueeze(1), rate.unsqueeze(1), z)  # (Ns, nsamples)
    strata = torch.floor(B * u.reshape(-1)).long().clamp(0, B - 1)
    assert torch.equal(strata.sort().values, torch.arange(B))


def test_hetero_robustness_no_cap_warning():
    """Adversarial per-row spread, with strata in both tails, converges inside the iteration cap."""
    p = _hetero_particle(4.0, Ns=48, mass=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for seed in range(3):
            torch.manual_seed(5000 + seed)
            y = sample_stratified(p, 1, tol=1e-9)
            assert torch.isfinite(y).all() and torch.isfinite(p.outer_log_prob(y)).all()


def test_particle_without_stratified_law_falls_back_to_iid():
    """A particle declaring no law gets a correct iid draw."""
    from beans.particle import AbstractParticle

    class _Dummy(AbstractParticle):
        def sample(self, nsamples):
            y = self.condition.new_ones(self.condition.shape[0], nsamples)
            return y, torch.zeros_like(y)

        def get_log_prob(self, y):
            return torch.zeros_like(y)

    # eta: the base sample_outer only exists at p == 0
    p = _Dummy(mass=1.0, is_boson=True, temperature=1.3, dofs=1, g_measure="eta")
    p.condition = torch.zeros(1, 0)
    y = sample_stratified(p, 8)
    torch.testing.assert_close(y, torch.ones(1, 8), rtol=0, atol=0)


def _dz_dy(p, y):
    y = y.clone().requires_grad_(True)
    z = _z_of(p, y)
    return torch.autograd.grad(z.sum(), y)[0].detach()


# spans particle class, measure, and pooled / per-row rows; the boson has w = 1 and Z = 1
LAW_CASES = [
    ("boson-number", lambda: _particle(mass=0.3, g_measure="number", Ns=3)),
    ("fermion-number", lambda: _fermion_particle(mass=0.3, Ns=3, g_measure="number")),
    ("equi-boson-massive-eta", lambda: _equi_particle(0.5, True, 0.0, Ns=3)),
    (
        "equi-fermion-massless-number",
        lambda: _equi_particle(0.0, False, 0.1, Ns=3, g_measure="number"),
    ),
    ("fermion-per-row", lambda: _fermion_hetero_particle(spread=0.6, Ns=4)),
]


@pytest.mark.parametrize("name,factory", LAW_CASES, ids=[c[0] for c in LAW_CASES])
def test_law_density_and_normalization(name, factory):
    """The law's unnormalized density is the particle's outer density times the row's Z_tab."""
    p = factory()
    law = p.stratified_law()
    y = torch.linspace(0.05, 6.0, 150).unsqueeze(0).expand(law.n_rows, -1).clone()
    z = _z_of(p, y)
    w = 1.0 if law.weight_fn is None else law.weight_fn(z)
    Z = torch.ones(1).double() if law.weight_fn is None else _weighted_cdf_table(law, 64)[-1]
    lp_mix = _mixture_log_pdf(law.log_weights, law.conc, law.rate, z)
    q_unnorm = (lp_mix.exp() * w * _dz_dy(p, y).abs()).clamp(min=1e-300)
    logratio = q_unnorm.log() - p.outer_log_prob(y)
    assert float(logratio.std(dim=-1).max()) < 1e-8, (name, logratio.std(dim=-1))
    target = Z.log().expand(law.n_rows).to(logratio.dtype)
    torch.testing.assert_close(logratio.mean(dim=-1), target, rtol=0, atol=1e-4)


def test_degenerate_fermion_converges_under_cap():
    """A degenerate fermion, deg = (mu - m)/T ~ 1.9, needs no Fermi-surface handling."""
    p = _equi_particle(0.5, False, 3.0, Ns=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        torch.manual_seed(43)
        y = sample_stratified(p, 80, tol=1e-6)
    assert torch.isfinite(y).all()


STRATUM_RECOVERY_CASES = [
    ("fermion-per-row", lambda: _fermion_hetero_particle(spread=0.6, Ns=20)),
    ("equi-fermion-massive-pooled", lambda: _equi_particle(0.5, False, 0.1, Ns=20)),
]


@pytest.mark.parametrize(
    "name,factory", STRATUM_RECOVERY_CASES, ids=[c[0] for c in STRATUM_RECOVERY_CASES]
)
def test_weighted_law_stratum_recovery(name, factory):
    """Recovering u_i from the solved z_i gives exactly one point per stratum on a weighted law."""
    B = 20
    p = factory()
    law = p.stratified_law()
    torch.manual_seed(9)
    y = sample_stratified(p, 1, tol=1e-9)
    z = _z_of(p, y).reshape(-1)
    zgrid = torch.linspace(1e-9, 60.0, 100_000, dtype=torch.float64)  # coarser misassigns strata
    zgrid_b = zgrid.unsqueeze(0).expand(B, -1)
    pdf_grid = _mixture_log_pdf(law.log_weights, law.conc, law.rate, zgrid_b).exp() * law.weight_fn(
        zgrid_b
    )
    cdf_grid = torch.cumsum(pdf_grid, -1) * (zgrid[1] - zgrid[0])
    cdf_grid = cdf_grid / cdf_grid[:, -1:]
    idx = torch.searchsorted(zgrid, z.clamp(max=zgrid[-1] - 1e-6))
    u_row = cdf_grid.gather(-1, idx.unsqueeze(-1).clamp(max=zgrid.shape[0] - 1)).squeeze(-1)
    strata = torch.floor(B * u_row).long().clamp(0, B - 1)
    assert torch.equal(strata.sort().values, torch.arange(B))


def test_law_row_count():
    """Pooling is gated on condition_dim: direct params emit one row, an MLP head every row."""
    law = _fermion_particle(mass=0.3, Ns=5).stratified_law()
    assert law.log_weights.shape[0] == 1
    assert law.n_rows == 5

    law_mlp = _fermion_hetero_particle(spread=0.0, Ns=6).stratified_law()
    assert law_mlp.log_weights.shape[0] == 6
    assert law_mlp.n_rows == 6


def test_equi_massless_boson_stratum_recovery():
    """The unweighted exact path also pools and gives exactly one point per stratum."""
    B = 40
    p = _equi_particle(0.0, True, 0.0, Ns=B)
    law = p.stratified_law()
    assert law.weight_fn is None
    assert law.log_weights.shape[0] == 1
    torch.manual_seed(11)
    y = sample_stratified(p, 1, tol=1e-9)
    z = _z_of(p, y).reshape(-1)
    u = mixture_cdf(law.log_weights[0], law.conc[0], law.rate[0], z)
    strata = torch.floor(B * u).long().clamp(0, B - 1)
    assert torch.equal(strata.sort().values, torch.arange(B))


def test_weighted_law_tol_and_ntab_invariance():
    """Tightening tol or the table resolution changes the iteration path, not the converged z."""
    p = _fermion_particle(mass=0.3, Ns=50)
    law = p.stratified_law()
    torch.manual_seed(3)
    u = torch.rand(1, 50).clamp(1e-9, 1 - 1e-9)

    z_tol8 = _sample_weighted(law, u, N_tab=64, tol=1e-8)
    z_tol6 = _sample_weighted(law, u, N_tab=64, tol=1e-6)
    torch.testing.assert_close(z_tol8, z_tol6, rtol=0, atol=1e-5)

    z_n32 = _sample_weighted(law, u, N_tab=32, tol=1e-8)
    z_n64 = _sample_weighted(law, u, N_tab=64, tol=1e-8)
    torch.testing.assert_close(z_n32, z_n64, rtol=0, atol=1e-6)


def test_weighted_newton_iteration_budget_at_production_shape():
    """Newton reaches tol in at most 8 panel evaluations at production batch size."""
    p = _fermion_particle(mass=0.3, Ns=256)
    law = p.stratified_law()
    torch.manual_seed(1)
    u = torch.rand(1, 256)

    calls = {"n": 0}

    def counting(law_, zl, zh):
        calls["n"] += 1
        return _panel_integrate(law_, zl, zh)

    with patch("beans.stratified._panel_integrate", counting):
        _sample_weighted(law, u, N_tab=64, tol=DEFAULT_TOL)
    assert calls["n"] - 1 <= 8, calls["n"] - 1  # -1 for the one-time tabulation call


def test_cap_warning_fires():
    """The bias warning fires when the cap cannot reach tol."""
    p = _fermion_particle(mass=0.3, Ns=1)
    law = p.stratified_law()
    u = torch.rand(1, 200).clamp(1e-9, 1 - 1e-9)
    with pytest.warns(UserWarning, match="iteration cap"):
        _sample_weighted(law, u, N_tab=64, tol=0.0)
