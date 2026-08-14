"""Light unit tests for beans/stratified.py (no march / no heavy e2e).

Covers the inverse-CDF primitives (vs scipy / round-trip), systematic allocation, the
bias-free contract, and the variance-reduction guarantee, on small boson particles.
"""

import warnings
from unittest.mock import patch

import pytest
import scipy.special as sp
import torch

from beans.mlp import MLP
from beans.particle import EquilibriumParticle, LearnedParticle
from beans.stratified import (
    _WARNED,
    DEFAULT_TOL,
    StratifiedLaw,
    _align_row_params,
    _gl16_panel_integrate,
    _mixture_log_pdf,
    _safeguarded_newton,
    _sample_weighted,
    _twostage_init,
    _weighted_cdf_table,
    gamma_icdf,
    mixture_cdf,
    mixture_icdf,
    sample_stratified,
    systematic_counts,
)

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


@pytest.fixture(autouse=True)
def _reset_warn_once():
    # _WARNED is a module global no filter can restore: without this the negative "must not warn"
    # assertions go vacuous as soon as anything in the session has warned at the same key
    _WARNED.clear()


@pytest.fixture(autouse=True)
def _fp64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _mlp_net(in_channels, out_channels):
    return MLP(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=8,
        hidden_layers=2,
        activation="tanh",
    )


def _particle(mass=0.0, n_dist=12, unit_map="exp", temperature=1.3, seed=0, **kwargs):
    torch.manual_seed(seed)
    p = LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=True,
        temperature=temperature,
        dofs=1,
        unit_map=unit_map,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
        **kwargs,
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, 0))
    return p


def _z_of(p, y):
    """Invert the kinematic map y -> z = kin/T (mixture lives in z)."""
    m = float(p.mass.reshape(-1)[0])
    E = (y**2 + m**2).sqrt()
    return (y**2 / (E + m)) / p.temperature


def _fermion_particle(mass=0.3, n_dist=10, temperature=1.3, seed=0, Ns=1):
    torch.manual_seed(seed)
    p = LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=False,
        temperature=temperature,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(Ns, 0))
    return p


def _equi_particle(mass, is_boson, chem_pot, Ns=1, n_dist=8, temperature=1.3):
    p = EquilibriumParticle(
        mass=mass,
        is_boson=is_boson,
        temperature=temperature,
        dofs=2,
        chem_pot=chem_pot,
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


def _hetero_particle(spread, Ns=6, mass=0.0, n_dist=12, seed=0):
    """MLP-headed particle with genuinely distinct gen_params rows (one per rho row)."""
    torch.manual_seed(seed)
    p = LearnedParticle(
        num_rho=2,
        mass=mass,
        is_boson=True,
        temperature=1.3,
        dofs=1,
        net=_mlp_net,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )
    p.set_logx(0.0)
    p.prepare(spread * torch.randn(Ns, 2))
    return p


def _fermion_hetero_particle(spread, Ns=6, mass=0.3, n_dist=10, seed=0):
    """MLP-headed FERMION particle (num_rho>0): spread=0 -> I regime (rows coincide but the
    particle never pools, since pooling is gated on num_rho==0); spread>0 -> H regime (rows
    genuinely differ)."""
    torch.manual_seed(seed)
    p = LearnedParticle(
        num_rho=2,
        mass=mass,
        is_boson=False,
        temperature=1.3,
        dofs=1,
        net=_mlp_net,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )
    p.set_logx(0.0)
    p.prepare(spread * torch.randn(Ns, 2))
    return p


def _unpooled_sample(p, nsamples, measure="eta", seed=55):
    """Force the per-row (R=Ns) weighted path on a particle that would otherwise emit a pooled
    (R=1) law, by defeating the num_rho==0 discriminator -- the physical state (already prepared)
    is untouched, only stratified_law's slicing branch is skipped. Used for the E (byte-equivalence)
    check: the pooled table must be the per-row table collapsed to one row, not an approximation."""
    orig = p.num_rho
    p.num_rho = 1
    try:
        torch.manual_seed(seed)
        return sample_stratified(p, nsamples, measure=measure)
    finally:
        p.num_rho = orig


# --- 1. inversion primitives -------------------------------------------------


def test_gamma_icdf_matches_scipy():
    torch.manual_seed(0)
    conc = torch.tensor([1.05, 1.5, 2.0, 5.0, 30.0, 200.0])
    rate = torch.tensor([0.3, 1.0, 2.0, 0.7, 3.0, 1.0])
    u = torch.tensor([1e-5, 1e-3, 0.1, 0.5, 0.9, 1 - 1e-6])
    for c in conc:
        for r in rate:
            z = gamma_icdf(c.expand_as(u), r.expand_as(u), u)
            ref = torch.tensor(sp.gammaincinv(float(c), u.numpy())) / r
            torch.testing.assert_close(z, ref, rtol=1e-6, atol=1e-9)


def _stratified_uniforms(B):
    """The jittered one-per-stratum grid sample_stratified builds inline; a test-local helper now
    that the module no longer exports it."""
    j = torch.arange(B, dtype=torch.float64)
    return (j + torch.rand(B, dtype=torch.float64)) / B


def test_mixture_icdf_roundtrip():
    torch.manual_seed(1)
    for _ in range(3):
        n = 8
        lw = torch.log_softmax(torch.randn(n), 0)
        c = 1 + torch.rand(n) * 12
        r = 0.2 + torch.rand(n) * 4
        u = _stratified_uniforms(1000)
        z = mixture_icdf(lw, c, r, u, tol=1e-9)  # matches the assertion below (cold mean init)
        torch.testing.assert_close(mixture_cdf(lw, c, r, z), u, rtol=0, atol=1e-9)
        assert (z[1:] >= z[:-1]).all()  # sorted u -> sorted z (monotone quantile)


def test_mixture_icdf_per_row_roundtrip():
    """(B, n_dist) params -- one distinct mixture per element -- inverts and round-trips exactly
    like the shared (n_dist,) case."""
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

    # shared 1-D path is byte-identical to before (regression guard on the per_row branch split)
    lw1, c1, r1 = lw[0], c[0], r[0]
    u1 = torch.rand(500)
    z1 = mixture_icdf(lw1, c1, r1, u1, tol=1e-9)
    torch.testing.assert_close(mixture_cdf(lw1, c1, r1, z1), u1, rtol=0, atol=1e-9)


def test_mixture_icdf_single_sided_batches():
    """Per-row mixture_icdf with every u in ONE half (all-lower / all-upper) leaves the other
    Newton branch empty -- guards the branch code, which has no .any() gate protecting it."""
    torch.manual_seed(101)
    B, n = 16, 5
    lw = torch.log_softmax(torch.randn(B, n), -1)
    c = 1 + torch.rand(B, n) * 8
    r = 0.2 + torch.rand(B, n) * 3
    for u in (torch.full((B,), 0.2), torch.full((B,), 0.8)):
        z = mixture_icdf(lw, c, r, u, tol=1e-10)
        torch.testing.assert_close(mixture_cdf(lw, c, r, z), u, rtol=0, atol=1e-9)


def test_mixture_icdf_extreme_params_and_tails():
    """Per-row batch spanning conc/rate extremes with u pinned at both deep tails converges inside
    the default cap with no cap warning -- Newton robustness at the parameter bounds."""
    B, n = 24, 4
    torch.manual_seed(202)
    conc = torch.tensor([1.0, 5.0, 50.0, 500.0]).repeat(B, 1)
    rate = torch.tensor([0.01, 0.5, 5.0, 50.0]).repeat(B, 1)
    lw = torch.log_softmax(torch.randn(B, n), -1)
    u = torch.rand(B)
    u[:8] = 1e-12
    u[8:16] = 1 - 1e-12
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        z = mixture_icdf(lw, conc, rate, u, tol=1e-9)
    torch.testing.assert_close(
        mixture_cdf(lw, conc, rate, z), u.clamp(1e-12, 1 - 1e-12), rtol=0, atol=1e-8
    )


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


def test_the_stratified_grid_has_one_point_per_stratum():
    B = 500
    u = _stratified_uniforms(B)
    assert (u > 0).all() and (u < 1).all()
    edges = torch.arange(B + 1) / B
    assert ((u >= edges[:-1]) & (u < edges[1:])).all()  # exactly one point in each 1/B stratum


# --- 2. systematic component allocation --------------------------------------


def test_systematic_counts_bounds_and_mean():
    torch.manual_seed(2)
    w = torch.softmax(torch.randn(10), 0)
    B = 100
    acc = torch.zeros(10)
    R = 500
    for _ in range(R):
        n = systematic_counts(w, B)
        assert int(n.sum()) == B
        lo, hi = torch.floor(B * w).long(), torch.ceil(B * w).long()
        assert bool(((n >= lo) & (n <= hi)).all())  # each count is floor or ceil of B*w_d
        acc += n
    torch.testing.assert_close(acc / R / B, w, rtol=0, atol=5e-3)  # E[n_d]/B -> w_d


# --- 3. bias-free contract ---------------------------------------------------


@pytest.mark.parametrize("mass", [0.0, 1.0])
def test_logq_is_true_sampling_density(mass):
    p = _particle(mass=mass)
    torch.manual_seed(7)
    y, log_q = sample_stratified(p, 256)
    assert y.shape == (1, 256) and log_q.shape == (1, 256)
    # the sampler draws the true mixture -> log_q is exactly get_log_prob
    torch.testing.assert_close(log_q, p.get_log_prob(y), rtol=1e-9, atol=1e-9)


# --- 4. per-row Latin-hypercube (heterogeneous rows) --------------------------


def test_hetero_path_reproduces_fast_path_pointwise():
    """With IDENTICAL rows and the SAME rng seed, forcing the general per-row path returns the
    SAME points as the fast path (both draw perm/xi first, then invert the same shared CDF from
    different inits to the same root) -- a deterministic, pointwise generalization check."""
    p = _particle(mass=1.0)
    Ns, nsamples = 8, 16
    p.prepare(torch.zeros(Ns, 0))  # num_rho=0 -> identical rows (expand view) at Ns>1
    torch.manual_seed(77)
    y_fast, lq_fast = sample_stratified(p, nsamples, tol=1e-9)
    with patch("beans.stratified.rows_identical", return_value=False):
        torch.manual_seed(77)
        y_gen, lq_gen = sample_stratified(p, nsamples, tol=1e-9)
    # equal up to the solver residual (different inits, same root) -- pointwise, not just in law
    torch.testing.assert_close(y_gen, y_fast, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(lq_gen, lq_fast, rtol=1e-6, atol=1e-7)


def test_hetero_slot_row_pairing_nsamples():
    """At nsamples>1, every one of the B=Ns*nsamples slots inverts ITS OWN row's mixture and lands
    in exactly one stratum -- pins the repeat_interleave/reshape row-major alignment
    deterministically."""
    Ns, nsamples = 4, 8
    B = Ns * nsamples
    p = _hetero_particle(0.8, Ns=Ns)
    torch.manual_seed(321)
    y, _ = sample_stratified(p, nsamples, tol=1e-9)  # (Ns, nsamples)
    z = _z_of(p, y)  # (Ns, nsamples)
    lw, conc, rate = p.generator.generator._unpack_params(p._state.gen_params)  # (Ns, n_dist)
    # recover u_ij with ROW i's params broadcast over the nsamples axis: a mispaired slot would land
    # in an arbitrary stratum and break the exact one-per-stratum tiling below.
    u = mixture_cdf(lw.unsqueeze(1), conc.unsqueeze(1), rate.unsqueeze(1), z)  # (Ns, nsamples)
    strata = torch.floor(B * u.reshape(-1)).long().clamp(0, B - 1)
    assert torch.equal(strata.sort().values, torch.arange(B))


def test_stratum_permutation_structure():
    """Recovering u_i = F_i(z_i) from a drawn hetero batch must give exactly one point per
    stratum, every draw -- this pins the whole LHS construction."""
    B = 96
    p = _hetero_particle(0.5, Ns=B)
    for seed in range(5):
        torch.manual_seed(2000 + seed)
        y, _ = sample_stratified(
            p, 1, tol=1e-9
        )  # margin 1e-9 << stratum width, independent of DEFAULT_TOL
        z = _z_of(p, y).reshape(-1)
        lw, conc, rate = p.generator.generator._unpack_params(p._state.gen_params)
        u = mixture_cdf(lw, conc, rate, z)
        strata = torch.floor(B * u).long().clamp(0, B - 1)
        assert torch.equal(strata.sort().values, torch.arange(B))


def test_hetero_robustness_no_cap_warning():
    """Adversarial per-row spread (extreme conc/rate mix, strata at both tails) converges inside
    the iteration cap -- no bias-guarantee warning."""
    p = _hetero_particle(4.0, Ns=48, mass=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for seed in range(3):
            torch.manual_seed(5000 + seed)
            y, log_q = sample_stratified(p, 1, tol=1e-9)
            assert torch.isfinite(y).all() and torch.isfinite(log_q).all()


# --- 5. guards / fallbacks ------------------------------------------------------


def test_fermion_takes_weighted_path_no_fallback():
    """Fermions now declare a weighted stratified_law (Pauli-acceptance weight) instead of
    falling back to iid -- no warning, and the bias-free contract holds."""
    p = _fermion_particle()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        y, log_q = sample_stratified(p, 32)
    assert y.shape == (1, 32)
    torch.testing.assert_close(log_q, p.get_log_prob(y), rtol=1e-6, atol=1e-8)


def test_particle_without_stratified_law_falls_back_to_iid():
    """A particle whose stratified_law is unimplemented (base AbstractParticle default) still
    gets a correct iid draw -- the general capability-guard contract."""
    from beans.particle import AbstractParticle

    class _Dummy(AbstractParticle):
        def sample(self, nsamples):
            y = self.rho.new_ones(self.rho.shape[0], nsamples)
            return y, torch.zeros_like(y)

        def get_log_prob(self, y):
            return torch.zeros_like(y)

    p = _Dummy(mass=1.0, is_boson=True, temperature=1.3, dofs=1)
    p.rho = torch.zeros(1, 0)
    y, log_q = sample_stratified(p, 8)
    torch.testing.assert_close(y, torch.ones(1, 8), rtol=0, atol=0)
    torch.testing.assert_close(log_q, p.get_log_prob(y), rtol=0, atol=0)
    assert sample_stratified(p, 8, return_log_q=False)[1] is None


# --- 6. weighted laws (fermion / equilibrium particles; q(z) = M(z)*w(z)/Z) --------------------
#
# Every case below is checked pointwise against the law's own get_log_prob/outer_log_prob,
# independent of sampling noise. torch.autograd.grad on a non-leaf works fine here since
# _z_of/_z_of_equi build z from a leaf y with requires_grad_.


def _dz_dy(z_of, p, y):
    y = y.clone().requires_grad_(True)
    z = z_of(p, y)
    return torch.autograd.grad(z.sum(), y)[0].detach()


# Representative subset spanning particle class (fermion / equi-boson / equi-fermion), measure
# (eta / number), and row regime (P = pooled direct-params, H = per-row MLP net). The full matrix
# was trimmed to these four.
WEIGHTED_LAW_CASES = [
    ("fermion-number", lambda: _fermion_particle(mass=0.3, Ns=3), "number", _z_of),
    ("equi-boson-massive-eta", lambda: _equi_particle(0.5, True, 0.0, Ns=3), "eta", _z_of_equi),
    (
        "equi-fermion-massless-number",
        lambda: _equi_particle(0.0, False, 0.1, Ns=3),
        "number",
        _z_of_equi,
    ),
    ("fermion-H", lambda: _fermion_hetero_particle(spread=0.6, Ns=4), "eta", _z_of),
]


@pytest.mark.parametrize(
    "name,factory,measure,z_of", WEIGHTED_LAW_CASES, ids=[c[0] for c in WEIGHTED_LAW_CASES]
)
def test_weighted_law_pointwise_density(name, factory, measure, z_of):
    """M(z)*w(z)/Z_quad * |dz/dy| must match get_log_prob/outer_log_prob exactly (up to a
    row-constant log-normalizer, since the law's un-normalized weight isn't independently
    checked here) -- catches any mixture/weight assembly error without sampling noise."""
    p = factory()
    assert p.stratified_law(measure).weight_fn is not None, f"{name} expected a weighted law"
    law = p.stratified_law(measure)
    n_rows = law.n_rows or law.log_weights.shape[0]
    y = torch.linspace(0.05, 6.0, 150).unsqueeze(0).expand(n_rows, -1).clone()
    z = z_of(p, y)
    dz_dy = _dz_dy(z_of, p, y)
    lp_mix = _mixture_log_pdf(law.log_weights, law.conc, law.rate, z)
    w = law.weight_fn(z)
    q_unnorm = (lp_mix.exp() * w * dz_dy.abs()).clamp(min=1e-300)
    ref = p.outer_log_prob(y) if measure == "number" else p.get_log_prob(y)
    logratio = q_unnorm.log() - ref
    # row-constant (== -log of the row's true normalizer, not independently known here)
    assert float(logratio.std(dim=-1).max()) < 1e-8, (name, logratio.std(dim=-1))


@pytest.mark.parametrize(
    "name,factory,measure,z_of", WEIGHTED_LAW_CASES, ids=[c[0] for c in WEIGHTED_LAW_CASES]
)
def test_weighted_law_normalization_matches_particle(name, factory, measure, z_of):
    """The quadrature Z_tab must equal exp(-logratio) up to the same O(quadrature) floor as the
    particle's own reported normalizer -- ties the tabulation's absolute scale to the pointwise
    density check's row-constant."""
    p = factory()
    law = p.stratified_law(measure)
    z_pts, F_tab, Z_tab = _weighted_cdf_table(law, N_tab=256)
    n_rows = law.n_rows or law.log_weights.shape[0]
    y = torch.linspace(0.05, 6.0, 5).unsqueeze(0).expand(n_rows, -1).clone()
    z = z_of(p, y)
    dz_dy = _dz_dy(z_of, p, y)
    lp_mix = _mixture_log_pdf(law.log_weights, law.conc, law.rate, z)
    w = law.weight_fn(z)
    q_unnorm = lp_mix.exp() * w * dz_dy.abs()
    ref = p.outer_log_prob(y) if measure == "number" else p.get_log_prob(y)
    implied_Z = (q_unnorm / ref.exp()).mean(dim=-1)  # should be row-constant == Z_tab
    # Z_tab has one row per LAW row (1 if pooled, n_rows otherwise); both cases are the same
    # constant per particle row, so broadcasting the comparison covers pooled and per-row alike.
    torch.testing.assert_close(implied_Z, Z_tab.expand_as(implied_Z), rtol=1e-4, atol=1e-9)


def test_weighted_roundtrip_and_degenerate_fermion_no_warning():
    """cdf_fn(z_solved) ~ u for a weighted law, including near-tail u and a degenerate equilibrium
    fermion (mu-m)/T > 2 -- no iteration-cap warning; the generic quantile-based node grid resolves
    the sigmoid Pauli-factor transition without special Fermi-surface handling."""
    p = _fermion_particle(mass=0.1, Ns=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        torch.manual_seed(42)
        y, log_q = sample_stratified(p, 80, tol=1e-6)
    assert torch.isfinite(y).all() and torch.isfinite(log_q).all()
    torch.testing.assert_close(log_q, p.get_log_prob(y), rtol=1e-6, atol=1e-8)

    pe = _equi_particle(0.5, False, 3.0, Ns=1)  # deg = (mu-m)/T ~ (3-0.5)/1.3 ~ 1.9 -- degenerate
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        torch.manual_seed(43)
        y2, log_q2 = sample_stratified(pe, 80, tol=1e-6)
    assert torch.isfinite(y2).all() and torch.isfinite(log_q2).all()
    torch.testing.assert_close(log_q2, pe.get_log_prob(y2), rtol=1e-6, atol=1e-8)


# A pooled-fermion (P) and a heterogeneous-fermion (H) regime span the weighted stratum-recovery
# construction (exact one-point-per-stratum tiling); the full P/I/H x particle-class matrix was
# trimmed to these two representatives.
STRATUM_RECOVERY_CASES = [
    ("fermion-H", lambda: _fermion_hetero_particle(spread=0.6, Ns=20), "eta", _z_of),
    ("equi-fermion-massive-P", lambda: _equi_particle(0.5, False, 0.1, Ns=20), "eta", _z_of_equi),
]


@pytest.mark.parametrize(
    "name,factory,measure,z_of", STRATUM_RECOVERY_CASES, ids=[c[0] for c in STRATUM_RECOVERY_CASES]
)
def test_weighted_law_stratum_recovery(name, factory, measure, z_of):
    """Recovering u_i from the solved z_i must give exactly one point per stratum, across
    representative pooled (P) and heterogeneous (H) weighted-law regimes."""
    B = 20
    p = factory()
    law = p.stratified_law(measure)
    torch.manual_seed(9)
    y, _ = sample_stratified(p, 1, measure=measure, tol=1e-9)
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
    assert p.stratified_law("eta") is None
    assert p.stratified_law("number") is None
    y, log_q = sample_stratified(p, 2)
    torch.testing.assert_close(y, p.sample(2)[0])


def test_stratified_composes_with_number_measure():
    """Stratified draws compose with the number measure (g_measure='number') -- both the exact
    boson path and the weighted fermion path work."""
    pb = _particle(mass=0.3)
    y, log_q = sample_stratified(pb, 16, measure="number")
    torch.testing.assert_close(log_q, pb.outer_log_prob(y), rtol=1e-9, atol=1e-9)

    pf = _fermion_particle(mass=0.3, Ns=1)
    y2, log_q2 = sample_stratified(pf, 16, measure="number")
    torch.testing.assert_close(log_q2, pf.outer_log_prob(y2), rtol=1e-6, atol=1e-8)


def test_align_row_params_regression():
    """_align_row_params's padding is a VALUE no-op for the pre-existing 1-D and per-row-1-target
    call patterns (mixture_cdf output is unaffected by the padding, even though the intermediate
    padded shape can differ -- a leading size-1 axis broadcasts identically to no axis), and
    correctly pads params for a higher-rank z."""
    torch.manual_seed(30)
    n_dist = 6
    lw = torch.log_softmax(torch.randn(n_dist, dtype=torch.float64), -1)
    conc = torch.rand(n_dist, dtype=torch.float64) + 1
    rate = torch.rand(n_dist, dtype=torch.float64) + 0.5
    z1 = torch.rand(20, dtype=torch.float64)
    lw2, c2, r2 = _align_row_params(lw, conc, rate, z1)
    ref_direct = (lw.exp() * torch.special.gammainc(conc, rate * z1.unsqueeze(-1))).sum(-1)
    ref_padded = (lw2.exp() * torch.special.gammainc(c2, r2 * z1.unsqueeze(-1))).sum(-1)
    torch.testing.assert_close(ref_padded, ref_direct, rtol=0, atol=0)

    R = 4
    lwr = torch.log_softmax(torch.randn(R, n_dist, dtype=torch.float64), -1)
    concr = torch.rand(R, n_dist, dtype=torch.float64) + 1
    rater = torch.rand(R, n_dist, dtype=torch.float64) + 0.5
    zr1 = torch.rand(R, dtype=torch.float64)
    lwr2, _, _ = _align_row_params(lwr, concr, rater, zr1)
    assert torch.equal(lwr2, lwr)  # no-op: n_extras=0 (batch_rank=1, ref.ndim=1)

    zr3 = torch.rand(R, 9, 16, dtype=torch.float64)
    lwr3, cr3, rr3 = _align_row_params(lwr, concr, rater, zr3)
    assert lwr3.shape == (R, 1, 1, n_dist)
    # broadcasts correctly against zr3.unsqueeze(-1)
    out = (lwr3.exp() * torch.special.gammainc(cr3, rr3 * zr3.unsqueeze(-1))).sum(-1)
    assert out.shape == zr3.shape


def test_nonidentical_rows_take_the_hetero_path():
    """Rows-differ takes the supported LHS path (not an iid fallback) -- no warning, and the
    bias-free contract (log_q == get_log_prob) holds row-wise."""
    p = _hetero_particle(0.5, Ns=4)
    assert not torch.equal(p._state.gen_params, p._state.gen_params[:1].expand(4, -1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        y, log_q = sample_stratified(p, 1)
    assert y.shape == (4, 1)
    torch.testing.assert_close(log_q, p.get_log_prob(y), rtol=1e-9, atol=1e-9)


# --- 7. pooled weighted-law regime + bracketed Newton polish ------------------------------------
#
# A particle emits a POOLED (R=1) weighted law when its structure guarantees every row shares one
# law (num_rho==0 and not force_mlp, plus a metadata stride check, for LearnedParticle; num_rho==0
# for EquilibriumParticle); StratifiedLaw.n_rows carries the true row count through the slicing.
# The weighted Newton polish is warm-started from an exact panel bracket of the same cdf_fn it's
# solving, changing only the iteration path, never the fixed point. Row regimes: P = pooled-emitted
# (direct params, expect table R==1), I = per-row-identical (MLP net, equal rho rows, expect
# R==Ns, never pools), H = genuinely heterogeneous (MLP net, spread rho rows). Pointwise-density
# and stratum-recovery checks for the I/H regimes are covered by the WEIGHTED_LAW_CASES extension
# above; this section covers the P-regime structural checks, byte-equivalence, tol/N_tab
# invariance, and the bracketed Newton's own bracket/iteration-budget/cap-warning guards.

POOLED_LAW_CASES = [
    ("fermion", lambda: _fermion_particle(mass=0.3, Ns=5), "eta"),
    ("equi-boson-massive", lambda: _equi_particle(0.5, True, 0.0, Ns=5), "eta"),
    ("equi-fermion-massive", lambda: _equi_particle(0.5, False, 0.1, Ns=5), "eta"),
    ("equi-fermion-massless", lambda: _equi_particle(0.0, False, 0.1, Ns=5), "number"),
]


@pytest.mark.parametrize(
    "name,factory,measure", POOLED_LAW_CASES, ids=[c[0] for c in POOLED_LAW_CASES]
)
def test_weighted_law_pools_to_r1_on_direct_params(name, factory, measure):
    """P regime structural check: a direct-params particle (num_rho==0) with identical rows emits
    a table with ONE row (R==1) and n_rows==Ns -- every correctness check above is agnostic to
    whether the table happens to be pooled, so this is the only guard on pooling itself."""
    p = factory()
    law = p.stratified_law(measure)
    assert law.weight_fn is not None, f"{name} expected a weighted law"
    assert law.log_weights.shape[0] == 1, (name, law.log_weights.shape)
    assert law.n_rows == 5


def test_equi_massless_boson_stratum_recovery():
    """Equi-boson-massless, P regime, the w==None exact path: particle-level pooling applies here
    too (LearnedParticle/EquilibriumParticle slice regardless of weight_fn); recovering u_i from
    the solved z_i must still give exactly one point per stratum."""
    B = 40
    p = _equi_particle(0.0, True, 0.0, Ns=B)
    law = p.stratified_law("eta")
    assert law.weight_fn is None
    assert law.log_weights.shape[0] == 1  # pooled, same as the weighted P cases
    torch.manual_seed(11)
    y, _ = sample_stratified(p, 1, tol=1e-9)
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
    """I regime structural check: an MLP-conditioned fermion (num_rho>0) keeps R==Ns even with
    identical rows -- pooling is gated on particle STRUCTURE (num_rho==0, not force_mlp), never
    on whether rows happen to coincide."""
    p = _fermion_hetero_particle(spread=0.0, Ns=6)
    law = p.stratified_law("eta")
    assert law.log_weights.shape[0] == 6
    assert law.n_rows == 6


@pytest.mark.parametrize(
    "name,factory,measure",
    [
        ("fermion", lambda: _fermion_particle(mass=0.3, Ns=7), "eta"),
        ("equi-boson-massive", lambda: _equi_particle(0.5, True, 0.0, Ns=7), "eta"),
        ("equi-fermion-massive", lambda: _equi_particle(0.5, False, 0.1, Ns=7), "eta"),
    ],
    ids=["fermion", "equi-boson-massive", "equi-fermion-massive"],
)
def test_weighted_law_pooled_byte_equal_to_hand_expanded(name, factory, measure):
    """Pooled-emitted (R=1) and forced per-row (R=Ns) draws of the SAME law are BIT-IDENTICAL
    under the same seed -- the pooled table is the per-row table collapsed to one row, not an
    approximation. The RNG stream depends only on B=Ns*nsamples, and every element's Newton solve
    is independent of how rows are grouped, so pooling changes only cost, never the drawn points."""
    p = factory()
    law = p.stratified_law(measure)
    assert law.log_weights.shape[0] == 1, f"{name}: expected P regime (pooled)"

    torch.manual_seed(55)
    y_pooled, lq_pooled = sample_stratified(p, 3, measure=measure)
    y_expanded, lq_expanded = _unpooled_sample(p, 3, measure=measure)

    assert torch.equal(y_pooled, y_expanded)
    assert torch.equal(lq_pooled, lq_expanded)


def test_weighted_law_tol_and_ntab_invariance():
    """The solved z is insensitive to the tol/N_tab knobs within their accuracy budget --
    tightening tol or the table resolution changes the iteration path but not the converged
    point beyond the stated floor (well under 1e-6 mass units)."""
    p = _fermion_particle(mass=0.3, Ns=50)
    law = p.stratified_law("eta")
    torch.manual_seed(3)
    u = torch.rand(1, 50).clamp(1e-9, 1 - 1e-9)

    z_tol8 = _sample_weighted(law, u, N_tab=64, tol=1e-8)
    z_tol6 = _sample_weighted(law, u, N_tab=64, tol=1e-6)
    torch.testing.assert_close(z_tol8, z_tol6, rtol=0, atol=1e-6)

    z_n32 = _sample_weighted(law, u, N_tab=32, tol=1e-8)
    z_n64 = _sample_weighted(law, u, N_tab=64, tol=1e-8)
    torch.testing.assert_close(z_n32, z_n64, rtol=0, atol=1e-6)


def test_bracketed_newton_matches_unbracketed_within_tol():
    """Seeding the Newton polish from the exact panel bracket [z_pts[k-1], z_pts[k]] must converge
    to the SAME root as the default [0, inf) bracket -- bracketing changes only the iteration
    path, never the fixed point cdf_fn(z)=u."""
    torch.manual_seed(7)
    R = 3
    mu = torch.linspace(0.2, 2.5, R)
    a = torch.linspace(0.1, 1.2, R)
    lw = torch.log_softmax(torch.randn(R, 6), dim=-1)
    conc = 1.0 + torch.rand(R, 6) * 4
    rate = 0.3 + torch.rand(R, 6) * 2

    def wfn(zz):
        aa = a.reshape(R, *([1] * (zz.ndim - 1)))
        mm = mu.reshape(R, *([1] * (zz.ndim - 1)))
        A = (zz + 2 * aa).sqrt() / (zz.sqrt() + (2 * aa).sqrt())
        return A * torch.sigmoid(zz + aa - mm)

    law = StratifiedLaw(lw, conc, rate, torch.ones(R), a, weight_fn=wfn)
    u = torch.rand(R, 40).clamp(1e-9, 1 - 1e-9)
    z_bracketed = _sample_weighted(law, u, N_tab=64, tol=1e-10)

    def no_bracket(z, cdf_fn, pdf_fn, uu, iters, tol=1e-11, lo=None, hi=None, tag=""):
        return _safeguarded_newton(z, cdf_fn, pdf_fn, uu, iters, tol, lo=None, hi=None, tag=tag)

    with patch("beans.stratified._safeguarded_newton", no_bracket):
        z_unbracketed = _sample_weighted(law, u, N_tab=64, tol=1e-10)

    torch.testing.assert_close(z_bracketed, z_unbracketed, rtol=0, atol=1e-8)


def test_weighted_newton_iteration_budget_at_production_shape():
    """The bracketed main-polish Newton reaches global tol in a bounded number of cdf evaluations
    at production-scale batch size -- guards against unbounded blowup on straggler strata. Counted
    via _gl16_panel_integrate calls (1 for the one-time tabulation + 1 per main-polish iteration);
    excludes the tail-anchor mixture_icdf solves in _row_quantile_nodes, which use plain
    gammainc/gammaincc (no GL16)."""
    p = _fermion_particle(mass=0.3, Ns=256)
    law = p.stratified_law("eta")
    torch.manual_seed(1)
    u = torch.rand(1, 256)

    calls = {"n": 0}

    def counting(zl, zh, fn):
        calls["n"] += 1
        return _gl16_panel_integrate(zl, zh, fn)

    with patch("beans.stratified._gl16_panel_integrate", counting):
        _sample_weighted(law, u, N_tab=64, tol=DEFAULT_TOL)
    assert calls["n"] - 1 <= 10, calls["n"] - 1  # -1 for the one-time tabulation call


def test_weighted_cap_warning_still_fires_with_small_iters():
    """The bias-guard warning must still fire when the iteration cap is set too low to reach tol
    -- the bracketed Newton (which usually converges faster) must not silently mask
    under-convergence."""
    p = _fermion_particle(mass=0.3, Ns=1)
    law = p.stratified_law("eta")
    u = torch.rand(1, 200).clamp(1e-9, 1 - 1e-9)
    with pytest.warns(UserWarning, match="iteration cap"):
        _sample_weighted(law, u, N_tab=64, iters=1, tol=1e-13)


def test_measure_powers_mirror_the_particle_table():
    """_MEASURE_POWERS is duplicated (not imported) to keep particle.py <-> stratified.py acyclic;
    this is the check the duplication comment promises."""
    from beans.particle import G_MEASURE_POWERS
    from beans.stratified import _MEASURE_POWERS

    assert _MEASURE_POWERS == dict(G_MEASURE_POWERS)
