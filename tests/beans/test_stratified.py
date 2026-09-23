"""beans/stratified.py: the inverse-CDF primitives, the bias-free contract and stratum tiling."""

import warnings
from functools import partial
from unittest.mock import patch

import pytest
import torch

from beans.generator import GammaMixture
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


def _particle(mass=0.0, is_boson=True, n_dist=12, seed=0, Ns=1, g_measure="eta"):
    torch.manual_seed(seed)
    p = direct_particle(
        mass=mass, is_boson=is_boson, temperature=1.3, n_dist=n_dist, g_measure=g_measure
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(Ns, 0))
    return p


_fermion_particle = partial(_particle, mass=0.3, is_boson=False, n_dist=10)


def _equi_particle(mass, is_boson, mu, Ns=1, g_measure="eta"):
    kw = dict(
        mass=mass,
        is_boson=is_boson,
        temperature=1.3,
        dofs=2,
        g_measure=g_measure,
        n_dist=8,
        num_quad=64,
    )
    p = equilibrium_at_mu(mu, **kw) if mu else EquilibriumParticle(**kw)
    p.set_logx(0.0)
    p.prepare(torch.zeros(Ns, 0))
    return p


def _hetero_particle(spread, Ns=6, mass=0.0, is_boson=True, n_dist=12, seed=0):
    """MLP-headed particle; spread > 0 makes the rows differ."""
    torch.manual_seed(seed)
    p = LearnedParticle(
        condition_dim=2,
        mass=mass,
        is_boson=is_boson,
        temperature=1.3,
        dofs=1,
        g_measure="eta",
        net=TINY_MLP,
        generator_kwargs=dict(GEN_KWARGS, n_dist=n_dist),
    )
    p.set_logx(0.0)
    p.prepare(spread * torch.randn(Ns, 2))
    return p


_fermion_hetero_particle = partial(_hetero_particle, mass=0.3, is_boson=False, n_dist=10)


def _z_of(p, y):
    """Invert the kinematic map y -> z = kin/T per row."""
    m = p.mass.reshape(-1, *([1] * (y.ndim - 1)))
    T = p.get_temperature().reshape(-1, *([1] * (y.ndim - 1)))
    E = (y**2 + m**2).sqrt()
    return (y**2 / (E + m)) / T


def _assert_one_per_stratum(u):
    B = u.numel()
    strata = torch.floor(B * u.reshape(-1)).long().clamp(0, B - 1)
    assert torch.equal(strata.sort().values, torch.arange(B))


def _extreme_mixture():
    B = 24
    conc = torch.tensor([1.0, 5.0, 50.0, 500.0]).repeat(B, 1)
    rate = torch.tensor([0.01, 0.5, 5.0, 50.0]).repeat(B, 1)
    lw = torch.log_softmax(torch.randn(B, 4), -1)
    u = torch.rand(B)
    u[:8] = 1e-9
    u[8:16] = 1 - 1e-9
    return lw, conc, rate, u


def _wide_mixture():
    mix = GammaMixture(n_dist=50, conc_mean=2, conc_std=5, rate_mean=1, rate_std=1)
    lw, c, r = (t.detach() for t in mix._unpack_params(0.5 * torch.randn(150)))
    B = 2048
    u = (torch.randperm(B).double() + torch.rand(B).double()) / B
    u[:4] = torch.tensor([1e-12, 1e-8, 1 - 1e-8, 1 - 1e-12])
    return lw, c, r, u


@pytest.mark.parametrize("mixture", [_extreme_mixture, _wide_mixture], ids=["extreme", "wide"])
def test_mixture_icdf_tail_relative_accuracy(mixture):
    """The smaller tail mass matches u to relative tol within 8 Newton iterations and the cap."""
    torch.manual_seed(7)
    lw, c, r, u = mixture()
    with (
        warnings.catch_warnings(),
        patch("beans.stratified._mixture_log_pdf", wraps=_mixture_log_pdf) as pdf,
    ):
        warnings.simplefilter("error", UserWarning)
        z = mixture_icdf(lw, c, r, u, tol=1e-8)
    assert pdf.call_count <= 8  # one pdf evaluation per Newton iteration
    lo = u < 0.5
    torch.testing.assert_close(mixture_cdf(lw, c, r, z)[lo], u[lo], rtol=1e-7, atol=0)
    upper = mixture_cdf(lw, c, r, z, upper=True)
    torch.testing.assert_close(upper[~lo], (1 - u)[~lo], rtol=1e-7, atol=0)


UNWEIGHTED_CASES = [
    ("massless", lambda: _particle(mass=0.0), 256),
    ("massive", lambda: _particle(mass=1.0), 256),
    ("equi-pooled-rows", lambda: _equi_particle(0.0, True, 0.0, Ns=40), 1),
    ("per-row-nsamples", lambda: _hetero_particle(0.8, Ns=4), 8),
]


@pytest.mark.parametrize(
    "factory,nsamples", [c[1:] for c in UNWEIGHTED_CASES], ids=[c[0] for c in UNWEIGHTED_CASES]
)
def test_unweighted_draw_tiles_the_strata(factory, nsamples):
    """Each drawn y, mapped back through its own row's law CDF, lands one point per 1/B stratum."""
    p = factory()
    law = p.stratified_law()
    assert law.weight_fn is None
    torch.manual_seed(7)
    y = sample_stratified(p, nsamples, tol=1e-9)  # (Ns, nsamples)
    _assert_one_per_stratum(mixture_cdf(law.log_weights, law.conc, law.rate, _z_of(p, y)))


NO_CAP_CASES = [
    ("hetero-spread", lambda: _hetero_particle(4.0, Ns=48, mass=1.0), 1, 1e-9),
    ("degenerate-fermion", lambda: _equi_particle(0.5, False, 3.0), 80, 1e-6),
]


@pytest.mark.parametrize(
    "factory,nsamples,tol", [c[1:] for c in NO_CAP_CASES], ids=[c[0] for c in NO_CAP_CASES]
)
def test_draw_converges_inside_the_cap(factory, nsamples, tol):
    """Adversarial per-row spread and a degenerate fermion converge without the cap warning."""
    p = factory()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for seed in range(3):
            torch.manual_seed(5000 + seed)
            y = sample_stratified(p, nsamples, tol=tol)
            assert torch.isfinite(y).all() and torch.isfinite(p.outer_log_prob(y)).all()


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


@pytest.mark.parametrize("factory", [c[1] for c in LAW_CASES], ids=[c[0] for c in LAW_CASES])
def test_law_density_and_normalization(factory):
    """The law's unnormalized density is the particle's outer density times the row's Z_tab."""
    p = factory()
    law = p.stratified_law()
    y = torch.linspace(0.05, 6.0, 150).unsqueeze(0).expand(law.n_rows, -1).clone()
    y.requires_grad_(True)
    z = _z_of(p, y)
    dz_dy = torch.autograd.grad(z.sum(), y)[0]
    y, z = y.detach(), z.detach()
    w = 1.0 if law.weight_fn is None else law.weight_fn(z)
    Z = torch.ones(1) if law.weight_fn is None else _weighted_cdf_table(law, 64)[-1]
    lp_mix = _mixture_log_pdf(law.log_weights, law.conc, law.rate, z)
    q_unnorm = (lp_mix.exp() * w * dz_dy.abs()).clamp(min=1e-300)
    logratio = q_unnorm.log() - p.outer_log_prob(y)
    assert float(logratio.std(dim=-1).max()) < 1e-8
    target = Z.log().expand(law.n_rows).to(logratio.dtype)
    torch.testing.assert_close(logratio.mean(dim=-1), target, rtol=0, atol=1e-4)


STRATUM_RECOVERY_CASES = [
    ("fermion-per-row", lambda: _fermion_hetero_particle(spread=0.6, Ns=20)),
    ("equi-fermion-massive-pooled", lambda: _equi_particle(0.5, False, 0.1, Ns=20)),
]


@pytest.mark.parametrize(
    "factory", [c[1] for c in STRATUM_RECOVERY_CASES], ids=[c[0] for c in STRATUM_RECOVERY_CASES]
)
def test_weighted_law_stratum_recovery(factory):
    """Recovering u_i from the solved z_i on an independent grid CDF tiles the strata."""
    p = factory()
    law = p.stratified_law()
    torch.manual_seed(9)
    z = _z_of(p, sample_stratified(p, 1, tol=1e-9)).reshape(-1)
    # geometric grid + trapezoid: resolves the power-law head at z -> 0
    zgrid = torch.logspace(-9, 2, 8000)
    zgrid_r = zgrid.expand(law.log_weights.shape[0], -1)
    pdf = _mixture_log_pdf(law.log_weights, law.conc, law.rate, zgrid_r).exp()
    cdf = torch.cumulative_trapezoid(pdf * law.weight_fn(zgrid_r), zgrid, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1)
    cdf = (cdf / cdf[:, -1:]).expand(z.shape[0], -1)
    idx = torch.searchsorted(zgrid, z).clamp(1, zgrid.shape[0] - 1).unsqueeze(-1)
    frac = ((z.unsqueeze(-1) - zgrid[idx - 1]) / (zgrid[idx] - zgrid[idx - 1])).clamp(0, 1)
    u = cdf.gather(-1, idx - 1) + frac * (cdf.gather(-1, idx) - cdf.gather(-1, idx - 1))
    _assert_one_per_stratum(u)


def test_weighted_law_tol_and_ntab_invariance():
    """Tightening tol or the table resolution changes the iteration path, not the converged z."""
    law = _fermion_particle(mass=0.3, Ns=50).stratified_law()
    torch.manual_seed(3)
    u = torch.rand(1, 50).clamp(1e-9, 1 - 1e-9)

    z_tol8 = _sample_weighted(law, u, N_tab=64, tol=1e-8)
    z_tol6 = _sample_weighted(law, u, N_tab=64, tol=1e-6)
    torch.testing.assert_close(z_tol8, z_tol6, rtol=0, atol=1e-5)

    z_n32 = _sample_weighted(law, u, N_tab=32, tol=1e-8)
    torch.testing.assert_close(z_n32, z_tol8, rtol=0, atol=1e-6)


def test_weighted_newton_iteration_budget_at_production_shape():
    """Newton reaches tol in at most 8 panel evaluations at production batch size."""
    law = _fermion_particle(mass=0.3, Ns=256).stratified_law()
    torch.manual_seed(1)
    u = torch.rand(1, 256)
    with patch("beans.stratified._panel_integrate", wraps=_panel_integrate) as panel:
        _sample_weighted(law, u, N_tab=64, tol=DEFAULT_TOL)
    assert panel.call_count - 1 <= 8  # -1 for the one-time tabulation call


def test_cap_warning_fires():
    """The bias warning fires when the cap cannot reach tol."""
    law = _fermion_particle(mass=0.3, Ns=1).stratified_law()
    u = torch.rand(1, 200).clamp(1e-9, 1 - 1e-9)
    with pytest.warns(UserWarning, match="iteration cap"):
        _sample_weighted(law, u, N_tab=64, tol=0.0)
