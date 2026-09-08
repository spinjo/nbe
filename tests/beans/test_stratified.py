"""beans/stratified.py: the inverse-CDF primitives, the bias-free contract and stratum tiling."""

import warnings
from functools import partial
from unittest.mock import patch

import pytest
import torch

from beans.particle import EquilibriumParticle, LearnedParticle
from beans.stratified import (
    DEFAULT_TOL,
    _gl16_panel_integrate,
    _mixture_log_pdf,
    _sample_weighted,
    _twostage_init,
    _weighted_cdf_table,
    mixture_cdf,
    mixture_icdf,
    sample_stratified,
)

from ..conftest import GEN_KWARGS, TINY_MLP, direct_particle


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


def _z_of(p, y):
    """Invert the kinematic map y -> z = kin/T (mixture lives in z)."""
    m = float(p.mass.reshape(-1)[0])
    E = (y**2 + m**2).sqrt()
    return (y**2 / (E + m)) / p.temperature


def _equi_particle(mass, is_boson, chem_pot, Ns=1, n_dist=8, temperature=1.3, g_measure="eta"):
    p = EquilibriumParticle(
        mass=mass,
        is_boson=is_boson,
        temperature=temperature,
        dofs=2,
        chem_pot=chem_pot,
        g_measure=g_measure,
        n_dist=n_dist,
        num_quad=64,
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(Ns, 0))
    return p


def _z_of_equi(p, y):
    """Per-row mass/temperature (not just row 0) -- matches for the uniform-row P/I regimes and is
    required for the H regime, where a learnable EquilibriumParticle's temperature varies by row."""
    m = p.mass.reshape(-1, *([1] * (y.ndim - 1)))
    T = p.get_temperature().reshape(-1, *([1] * (y.ndim - 1)))
    E = (y**2 + m**2).sqrt()
    return (y**2 / (E + m)) / T


def _hetero_particle(spread, Ns=6, mass=0.0, is_boson=True, n_dist=12, seed=0, g_measure="eta"):
    """MLP-headed particle (condition_dim>0): spread=0 -> I regime (rows coincide but the particle
    never pools, since pooling is gated on condition_dim==0); spread>0 -> H regime (rows differ)."""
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


def _unpooled_sample(p, nsamples, seed=55):
    """Force the per-row (R=Ns) weighted path on a particle that would otherwise emit a pooled
    (R=1) law, by defeating the condition_dim==0 discriminator. The prepared physical state is
    untouched; only stratified_law's slicing branch is skipped. Used for the byte-equivalence check:
    the pooled table must be the per-row table collapsed to one row, not an approximation."""
    orig = p.condition_dim
    p.condition_dim = 1
    try:
        torch.manual_seed(seed)
        return sample_stratified(p, nsamples)
    finally:
        p.condition_dim = orig


# --- 1. inversion primitives -------------------------------------------------


def _sorted_uniforms(B):
    """One jittered point per 1/B stratum, in ascending order -- a monotone u to invert."""
    j = torch.arange(B, dtype=torch.float64)
    return (j + torch.rand(B, dtype=torch.float64)) / B


def test_mixture_icdf_per_row_roundtrip():
    """(B, n_dist) params -- one distinct mixture per element -- inverts and round-trips exactly
    like the shared (n_dist,) case, which must still broadcast against a (B,) u."""
    torch.manual_seed(21)
    B, n = 64, 8
    lw = torch.log_softmax(torch.randn(B, n), -1)
    c = 1 + torch.rand(B, n) * 12
    r = 0.2 + torch.rand(B, n) * 4
    u = torch.rand(B).clamp(1e-6, 1 - 1e-6)
    u[:5] = 1e-6
    u[5:10] = 1 - 1e-6
    z = mixture_icdf(lw, c, r, u, tol=1e-9)
    torch.testing.assert_close(mixture_cdf(lw, c, r, z), u, rtol=0, atol=1e-9)

    lw1, c1, r1 = lw[0], c[0], r[0]
    u1 = _sorted_uniforms(500)
    z1 = mixture_icdf(lw1, c1, r1, u1, tol=1e-9)
    torch.testing.assert_close(mixture_cdf(lw1, c1, r1, z1), u1, rtol=0, atol=1e-9)
    assert (z1[1:] >= z1[:-1]).all()  # sorted u -> sorted z (monotone quantile)


def test_mixture_icdf_extreme_params_and_tails():
    """Newton converges inside the default cap at the parameter bounds, with u out in both tails at
    the 1e-9 level the weighted tabulation asks for."""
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


def test_twostage_init_converges_within_default_budget():
    """_twostage_init: the raw within-component WH point is a good enough start that the default
    iteration cap converges to tight tol without tripping the bias-guarantee warning."""
    torch.manual_seed(22)
    B, n = 32, 6
    lw = torch.log_softmax(torch.randn(B, n), -1)
    c = 1 + torch.rand(B, n) * 12
    r = 0.2 + torch.rand(B, n) * 4
    u = torch.rand(B)
    z0 = _twostage_init(lw, c, r, u)
    assert torch.isfinite(z0).all() and (z0 > 0).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        z = mixture_icdf(lw, c, r, u, init=z0, tol=1e-9)
    torch.testing.assert_close(mixture_cdf(lw, c, r, z), u, rtol=0, atol=1e-9)


# --- 2. bias-free contract ---------------------------------------------------


@pytest.mark.parametrize("mass", [0.0, 1.0])
def test_draw_follows_the_declared_law(mass):
    """The drawn y, mapped back through the law's own CDF, must land one point per 1/B stratum --
    the sampler really inverts the mixture the particle declared, so outer_log_prob is its density.
    """
    B = 256
    p = _particle(mass=mass)
    torch.manual_seed(7)
    y = sample_stratified(p, B, tol=1e-9)
    assert y.shape == (1, B)
    law = p.stratified_law()
    u = mixture_cdf(law.log_weights[0], law.conc[0], law.rate[0], _z_of(p, y).reshape(-1))
    strata = torch.floor(B * u).long().clamp(0, B - 1)
    assert torch.equal(strata.sort().values, torch.arange(B))


# --- 3. per-row Latin-hypercube (heterogeneous rows) --------------------------


@pytest.mark.parametrize("seed", range(5))
def test_hetero_slot_row_pairing_nsamples(seed):
    """At nsamples>1, every one of the B=Ns*nsamples slots inverts its own row's mixture and lands
    in exactly one stratum, pinning the repeat_interleave/reshape row-major alignment."""
    Ns, nsamples = 4, 8
    B = Ns * nsamples
    p = _hetero_particle(0.8, Ns=Ns)
    torch.manual_seed(2000 + seed)
    y = sample_stratified(p, nsamples, tol=1e-9)  # (Ns, nsamples)
    z = _z_of(p, y)  # (Ns, nsamples)
    lw, conc, rate = p.generator.mixture._unpack_params(p._state.gen_params)  # (Ns, n_dist)
    # recover u_ij with row i's params broadcast over the nsamples axis: a mispaired slot would land
    # in an arbitrary stratum and break the exact one-per-stratum tiling below.
    u = mixture_cdf(lw.unsqueeze(1), conc.unsqueeze(1), rate.unsqueeze(1), z)  # (Ns, nsamples)
    strata = torch.floor(B * u.reshape(-1)).long().clamp(0, B - 1)
    assert torch.equal(strata.sort().values, torch.arange(B))


def test_hetero_robustness_no_cap_warning():
    """Adversarial per-row spread (extreme conc/rate mix, strata at both tails) converges inside
    the iteration cap -- no bias-guarantee warning."""
    p = _hetero_particle(4.0, Ns=48, mass=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for seed in range(3):
            torch.manual_seed(5000 + seed)
            y = sample_stratified(p, 1, tol=1e-9)
            assert torch.isfinite(y).all() and torch.isfinite(p.outer_log_prob(y)).all()


# --- 4. guards / fallbacks ------------------------------------------------------


def test_fermion_takes_weighted_path_no_fallback():
    """Fermions declare a weighted stratified_law (Pauli-acceptance weight) instead of falling back
    to iid -- no warning, and the bias-free contract holds."""
    p = _fermion_particle()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        y = sample_stratified(p, 32)
    assert y.shape == (1, 32)
    torch.testing.assert_close(p.outer_log_prob(y), p.get_log_prob(y), rtol=1e-6, atol=1e-8)


def test_particle_without_stratified_law_falls_back_to_iid():
    """A particle whose stratified_law is unimplemented (base AbstractParticle default) still
    gets a correct iid draw -- the general capability-guard contract."""
    from beans.particle import AbstractParticle

    class _Dummy(AbstractParticle):
        def sample(self, nsamples):
            y = self.condition.new_ones(self.condition.shape[0], nsamples)
            return y, torch.zeros_like(y)

        def get_log_prob(self, y):
            return torch.zeros_like(y)

    # g_measure="eta": the base sample_outer is the untilted draw only at p == 0 (a tilted draw
    # needs the class's own sampler), so an eta dummy is what a fallback-only species looks like
    p = _Dummy(mass=1.0, is_boson=True, temperature=1.3, dofs=1, g_measure="eta")
    p.condition = torch.zeros(1, 0)
    y = sample_stratified(p, 8)
    torch.testing.assert_close(y, torch.ones(1, 8), rtol=0, atol=0)
    torch.testing.assert_close(p.outer_log_prob(y), p.get_log_prob(y), rtol=0, atol=0)


# --- 5. weighted laws (fermion / equilibrium particles; q(z) = M(z)*w(z)/Z) --------------------


def _dz_dy(z_of, p, y):
    y = y.clone().requires_grad_(True)
    z = z_of(p, y)
    return torch.autograd.grad(z.sum(), y)[0].detach()


# Spans particle class, measure, and row regime (P = pooled direct-params, H = per-row MLP net).
WEIGHTED_LAW_CASES = [
    ("fermion-number", lambda: _fermion_particle(mass=0.3, Ns=3, g_measure="number"), _z_of),
    ("equi-boson-massive-eta", lambda: _equi_particle(0.5, True, 0.0, Ns=3), _z_of_equi),
    (
        "equi-fermion-massless-number",
        lambda: _equi_particle(0.0, False, 0.1, Ns=3, g_measure="number"),
        _z_of_equi,
    ),
    ("fermion-H", lambda: _fermion_hetero_particle(spread=0.6, Ns=4), _z_of),
]


@pytest.mark.parametrize(
    "name,factory,z_of", WEIGHTED_LAW_CASES, ids=[c[0] for c in WEIGHTED_LAW_CASES]
)
def test_weighted_law_pointwise_density(name, factory, z_of):
    """The tabulated density matches get_log_prob up to a row constant, catching a mixture or weight
    assembly error without sampling noise."""
    p = factory()
    assert p.stratified_law().weight_fn is not None, f"{name} expected a weighted law"
    law = p.stratified_law()
    n_rows = law.n_rows or law.log_weights.shape[0]
    y = torch.linspace(0.05, 6.0, 150).unsqueeze(0).expand(n_rows, -1).clone()
    z = z_of(p, y)
    dz_dy = _dz_dy(z_of, p, y)
    lp_mix = _mixture_log_pdf(law.log_weights, law.conc, law.rate, z)
    w = law.weight_fn(z)
    q_unnorm = (lp_mix.exp() * w * dz_dy.abs()).clamp(min=1e-300)
    ref = p.outer_log_prob(y)
    logratio = q_unnorm.log() - ref
    # row-constant (== -log of the row's true normalizer, not independently known here)
    assert float(logratio.std(dim=-1).max()) < 1e-8, (name, logratio.std(dim=-1))


@pytest.mark.parametrize(
    "name,factory,z_of", WEIGHTED_LAW_CASES, ids=[c[0] for c in WEIGHTED_LAW_CASES]
)
def test_weighted_law_normalization_matches_particle(name, factory, z_of):
    """The quadrature normalizer matches the particle's own, which fixes the row constant the
    pointwise density check leaves free."""
    p = factory()
    law = p.stratified_law()
    z_pts, F_tab, Z_tab = _weighted_cdf_table(law, N_tab=256)
    n_rows = law.n_rows or law.log_weights.shape[0]
    y = torch.linspace(0.05, 6.0, 5).unsqueeze(0).expand(n_rows, -1).clone()
    z = z_of(p, y)
    dz_dy = _dz_dy(z_of, p, y)
    lp_mix = _mixture_log_pdf(law.log_weights, law.conc, law.rate, z)
    w = law.weight_fn(z)
    q_unnorm = lp_mix.exp() * w * dz_dy.abs()
    ref = p.outer_log_prob(y)
    implied_Z = (q_unnorm / ref.exp()).mean(dim=-1)  # should be row-constant == Z_tab
    # Z_tab has one row per law row (1 if pooled, n_rows otherwise); both cases are the same
    # constant per particle row, so broadcasting the comparison covers pooled and per-row alike.
    torch.testing.assert_close(implied_Z, Z_tab.expand_as(implied_Z), rtol=1e-4, atol=1e-9)


def test_weighted_roundtrip_and_degenerate_fermion_no_warning():
    """The weighted inverse-CDF round trip holds into the tails and on a degenerate fermion, with no
    special Fermi-surface handling and no iteration-cap warning."""
    p = _fermion_particle(mass=0.1, Ns=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        torch.manual_seed(42)
        y = sample_stratified(p, 80, tol=1e-6)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(p.outer_log_prob(y), p.get_log_prob(y), rtol=1e-6, atol=1e-8)

    pe = _equi_particle(0.5, False, 3.0, Ns=1)  # deg = (mu-m)/T ~ (3-0.5)/1.3 ~ 1.9 -- degenerate
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        torch.manual_seed(43)
        y2 = sample_stratified(pe, 80, tol=1e-6)
    assert torch.isfinite(y2).all()
    torch.testing.assert_close(pe.outer_log_prob(y2), pe.get_log_prob(y2), rtol=1e-6, atol=1e-8)


# Pooled (P) and heterogeneous (H) fermions span the weighted stratum-recovery construction.
STRATUM_RECOVERY_CASES = [
    ("fermion-H", lambda: _fermion_hetero_particle(spread=0.6, Ns=20), _z_of),
    ("equi-fermion-massive-P", lambda: _equi_particle(0.5, False, 0.1, Ns=20), _z_of_equi),
]


@pytest.mark.parametrize(
    "name,factory,z_of", STRATUM_RECOVERY_CASES, ids=[c[0] for c in STRATUM_RECOVERY_CASES]
)
def test_weighted_law_stratum_recovery(name, factory, z_of):
    """Recovering u_i from the solved z_i must give exactly one point per stratum, across
    representative pooled (P) and heterogeneous (H) weighted-law regimes."""
    B = 20
    p = factory()
    law = p.stratified_law()
    torch.manual_seed(9)
    y = sample_stratified(p, 1, tol=1e-9)
    z = z_of(p, y).reshape(-1)
    zgrid = torch.linspace(
        1e-9, 60.0, 100_000, dtype=torch.float64
    )  # fine grid: coarser misassigns strata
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


def test_em_particle_stratified_law_is_none():
    """EMParticle's identity dummy declares no stratified_law -- iid passthrough, matching its
    sample_outer/outer_log_prob identity overrides."""
    from experiments.neff.particle import EMParticle

    p = EMParticle(mass=0.0, is_boson=False, temperature=1.3, dofs=2, n_dist=4, num_quad=16)
    p.set_logx(0.0)
    p.prepare(torch.zeros(3, 0))
    assert p.stratified_law() is None
    y = sample_stratified(p, 2)
    torch.testing.assert_close(y, p.sample(2)[0])


def test_stratified_composes_with_number_measure():
    """Stratified draws compose with the number measure on both the exact boson and weighted fermion
    paths, and stay in the tilted measure."""
    pb = _particle(mass=0.3, g_measure="number")
    y = sample_stratified(pb, 16)
    assert torch.isfinite(pb.outer_log_prob(y)).all()
    assert not torch.allclose(pb.outer_log_prob(y), pb.get_log_prob(y))

    pf = _fermion_particle(mass=0.3, Ns=1, g_measure="number")
    y2 = sample_stratified(pf, 16)
    assert torch.isfinite(pf.outer_log_prob(y2)).all()
    assert not torch.allclose(pf.outer_log_prob(y2), pf.get_log_prob(y2))


def test_nonidentical_rows_take_the_hetero_path():
    """Differing rows take the supported LHS path rather than an iid fallback: no warning, and the
    bias-free contract (log_q == get_log_prob) holds row-wise."""
    p = _hetero_particle(0.5, Ns=4)
    assert not torch.equal(p._state.gen_params, p._state.gen_params[:1].expand(4, -1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        y = sample_stratified(p, 1)
    assert y.shape == (4, 1)
    torch.testing.assert_close(p.outer_log_prob(y), p.get_log_prob(y), rtol=1e-9, atol=1e-9)


# --- 6. pooled weighted-law regime -------------------------------------------------------------

POOLED_LAW_CASES = [
    ("fermion", lambda: _fermion_particle(mass=0.3, Ns=5)),
    ("equi-boson-massive", lambda: _equi_particle(0.5, True, 0.0, Ns=5)),
    ("equi-fermion-massive", lambda: _equi_particle(0.5, False, 0.1, Ns=5)),
    ("equi-fermion-massless", lambda: _equi_particle(0.0, False, 0.1, Ns=5, g_measure="number")),
]


@pytest.mark.parametrize("name,factory", POOLED_LAW_CASES, ids=[c[0] for c in POOLED_LAW_CASES])
def test_weighted_law_pools_to_r1_on_direct_params(name, factory):
    """A direct-params particle emits a one-row table, which is the only guard on pooling itself."""
    p = factory()
    law = p.stratified_law()
    assert law.weight_fn is not None, f"{name} expected a weighted law"
    assert law.log_weights.shape[0] == 1, (name, law.log_weights.shape)
    assert law.n_rows == 5


def test_equi_massless_boson_stratum_recovery():
    """On the unweighted exact path pooling still applies, and recovering u from the solved z gives
    exactly one point per stratum."""
    B = 40
    p = _equi_particle(0.0, True, 0.0, Ns=B)
    law = p.stratified_law()
    assert law.weight_fn is None
    assert law.log_weights.shape[0] == 1  # pooled, same as the weighted P cases
    torch.manual_seed(11)
    y = sample_stratified(p, 1, tol=1e-9)
    z = _z_of_equi(p, y).reshape(-1)
    n_rows = law.n_rows or law.log_weights.shape[0]
    lw, conc, rate = (
        law.log_weights.expand(n_rows, -1),
        law.conc.expand(n_rows, -1),
        law.rate.expand(n_rows, -1),
    )
    u = mixture_cdf(lw, conc, rate, z)
    strata = torch.floor(B * u).long().clamp(0, B - 1)
    assert torch.equal(strata.sort().values, torch.arange(B))


def test_weighted_fermion_mlp_net_never_pools():
    """Pooling is gated on condition_dim, not on whether rows coincide, so an MLP head keeps every
    row."""
    p = _fermion_hetero_particle(spread=0.0, Ns=6)
    law = p.stratified_law()
    assert law.log_weights.shape[0] == 6
    assert law.n_rows == 6


@pytest.mark.parametrize(
    "name,factory",
    [
        ("fermion", lambda: _fermion_particle(mass=0.3, Ns=7)),
        ("equi-boson-massive", lambda: _equi_particle(0.5, True, 0.0, Ns=7)),
        ("equi-fermion-massive", lambda: _equi_particle(0.5, False, 0.1, Ns=7)),
    ],
    ids=["fermion", "equi-boson-massive", "equi-fermion-massive"],
)
def test_weighted_law_pooled_byte_equal_to_hand_expanded(name, factory):
    """Pooled and forced per-row draws of the same law are bit-identical, so pooling changes only
    cost."""
    p = factory()
    law = p.stratified_law()
    assert law.log_weights.shape[0] == 1, f"{name}: expected P regime (pooled)"

    torch.manual_seed(55)
    y_pooled = sample_stratified(p, 3)
    y_expanded = _unpooled_sample(p, 3)

    assert torch.equal(y_pooled, y_expanded)


def test_weighted_law_tol_and_ntab_invariance():
    """The solved z is insensitive to the tol/N_tab knobs within their accuracy budget: tightening
    tol or the table resolution changes the iteration path but not the converged point."""
    p = _fermion_particle(mass=0.3, Ns=50)
    law = p.stratified_law()
    torch.manual_seed(3)
    u = torch.rand(1, 50).clamp(1e-9, 1 - 1e-9)

    z_tol8 = _sample_weighted(law, u, N_tab=64, tol=1e-8)
    z_tol6 = _sample_weighted(law, u, N_tab=64, tol=1e-6)
    torch.testing.assert_close(z_tol8, z_tol6, rtol=0, atol=1e-6)

    z_n32 = _sample_weighted(law, u, N_tab=32, tol=1e-8)
    z_n64 = _sample_weighted(law, u, N_tab=64, tol=1e-8)
    torch.testing.assert_close(z_n32, z_n64, rtol=0, atol=1e-6)


def test_weighted_newton_iteration_budget_at_production_shape():
    """The main-polish Newton reaches tol in a bounded number of cdf evaluations at production batch
    size, so straggler strata cannot blow the budget up."""
    p = _fermion_particle(mass=0.3, Ns=256)
    law = p.stratified_law()
    torch.manual_seed(1)
    u = torch.rand(1, 256)

    calls = {"n": 0}

    def counting(zl, zh, fn):
        calls["n"] += 1
        return _gl16_panel_integrate(zl, zh, fn)

    with patch("beans.stratified._gl16_panel_integrate", counting):
        _sample_weighted(law, u, N_tab=64, tol=DEFAULT_TOL)
    assert calls["n"] - 1 <= 15, calls["n"] - 1  # -1 for the one-time tabulation call


def test_weighted_cap_warning_still_fires_with_small_iters():
    """The bias-guard warning must fire when the iteration cap is set too low to reach tol."""
    p = _fermion_particle(mass=0.3, Ns=1)
    law = p.stratified_law()
    u = torch.rand(1, 200).clamp(1e-9, 1 - 1e-9)
    with pytest.warns(UserWarning, match="iteration cap"):
        _sample_weighted(law, u, N_tab=64, iters=1, tol=1e-13)
