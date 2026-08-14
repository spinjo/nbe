"""Rho-resolved moment pins: with a rho-conditional march the outer batch spans many control points,
so a plain IS sum only pins a moment's PRIOR AVERAGE. Weighting the rows by the normalized Legendre
features phi_k(rho) pins the first K coefficients of the moment's error curve over the prior."""

import math

import pytest
import torch

from beans.conditioning import legendre_features
from beans.mlp import MLP
from beans.natgrad import GramEighSolver
from beans.particle import LearnedParticle

from .conftest import MockBath
from .test_stepper import GEN_KWARGS, _eta_particle, _run_moment_solve, _stepper


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def _rho_particle(Ns=96, seed=0, n_dist=5):
    """An MLP-headed particle over genuinely distinct control points -- the conditional regime."""
    torch.manual_seed(seed)

    def net(in_channels, out_channels):
        return MLP(in_channels, out_channels, hidden_channels=16, hidden_layers=2)

    p = LearnedParticle(
        net=net,
        num_rho=1,
        mass=2.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )
    rho = torch.linspace(-1.0, 1.0, Ns).unsqueeze(-1)
    p.prepare(rho)
    return p, rho


def _inputs(p, rho, y):
    q = p.outer_log_prob(y, power=1).reshape(-1).exp().detach()
    return q, p.get_energy(y).reshape(-1).detach()


def test_order_one_rows_and_state_match_the_legacy_path_bit_for_bit():
    """phi_0 == 1, so K=1 must reproduce the unweighted single-control-point rows and residual
    exactly -- not merely up to rounding. This is what keeps every existing run unchanged."""
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = _eta_particle(Ns=Ns)
    q, _ = _inputs(p, rs, y)
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    t = 1.05 * g
    w = 1.0 / (q * g).clamp(min=p.eps)

    s = _stepper(p, MockBath(const=0.0), pin_number=True, pin_energy=True)
    legacy_tg = s._moment_targets(p, y, q, t)
    legacy_rows = s._moment_rows(p, y, q, w, legacy_tg)
    legacy_r = s._moment_state(p, rs, y, q, legacy_tg)[0]

    s.moment_rho_order = 1  # explicit: the K=1 fast path must not go through phi at all
    assert s._rho_features(rs) is None
    tg = s._moment_targets(p, y, q, t, phi=s._rho_features(rs))
    assert torch.equal(s._moment_rows(p, y, q, w, tg, phi=s._rho_features(rs)), legacy_rows)
    assert torch.equal(s._moment_state(p, rs, y, q, tg, phi=s._rho_features(rs))[0], legacy_r)


def test_rows_are_the_legendre_weighted_copies_of_the_base_rows():
    """Column layout is base-row outer, feature inner -- the residual vector must agree."""
    K, Ns = 3, 96
    y = torch.linspace(0.05, 6.0, Ns)
    p, rho = _rho_particle(Ns=Ns)
    q, _ = _inputs(p, rho, y)
    g = p.fit_quantity(rho, y).reshape(-1).detach()
    w = 1.0 / (q * g).clamp(min=p.eps)
    s = _stepper(p, MockBath(const=0.0), pin_number=True, pin_energy=True, moment_rho_order=K)

    tg = s._moment_targets(p, y, q, 1.05 * g)
    base = s._moment_rows(p, y, q, w, tg)  # (Ns, 2)
    phi = legendre_features(rho, K)
    rows = s._moment_rows(p, y, q, w, s._moment_targets(p, y, q, 1.05 * g, phi=phi), phi=phi)
    assert rows.shape == (Ns, 2 * K)
    for b in range(2):
        for k in range(K):
            torch.testing.assert_close(rows[:, b * K + k], base[:, b] * phi[:, k])


def test_tensor_product_orders_resolve_a_second_rho_channel():
    """A per-axis order list builds the product feature basis; an int order on a 2-column rho
    refuses instead of silently projecting column 0 alone (the measured bias trap)."""
    Ns = 32
    p, _ = _eta_particle(Ns=Ns)
    s = _stepper(p, MockBath(const=0.0), pin_number=True, pin_energy=True, moment_rho_order=[3, 2])
    assert s.moment_rho_order == [3, 2]
    rho2 = torch.stack([torch.linspace(-1, 1, Ns), torch.linspace(1, -1, Ns)], dim=-1)
    phi = s._rho_features(rho2)
    assert phi.shape == (Ns, 6)
    f0 = legendre_features(rho2[:, :1], 3)
    f1 = legendre_features(rho2[:, 1:], 2)
    torch.testing.assert_close(phi, (f0.unsqueeze(-1) * f1.unsqueeze(1)).reshape(Ns, 6))
    with pytest.raises(AssertionError, match="rho channel"):
        legendre_features(rho2, 3)


def test_a_prior_average_pin_leaves_the_rho_dependent_error_untouched():
    """The motivating defect: a target whose number error is odd in rho has ZERO prior average, so
    the K=1 pin sees no residual at all while the K=2 pin sees a large one."""
    K, Ns = 2, 96
    y = torch.linspace(0.05, 6.0, Ns)
    p, rho = _rho_particle(Ns=Ns)
    q, _ = _inputs(p, rho, y)
    g = p.fit_quantity(rho, y).reshape(-1).detach()
    t = g * (1.0 + 0.05 * rho.reshape(-1))  # odd in rho -> cancels in the plain IS sum

    s1 = _stepper(p, MockBath(const=0.0), pin_number=True, pin_energy=False)
    r1 = s1._moment_state(p, rho, y, q, s1._moment_targets(p, y, q, t))[0]
    phi = legendre_features(rho, K)
    s2 = _stepper(p, MockBath(const=0.0), pin_number=True, pin_energy=False, moment_rho_order=K)
    r2 = s2._moment_state(p, rho, y, q, s2._moment_targets(p, y, q, t, phi=phi), phi=phi)[0]

    assert abs(float(r1[0])) < 2e-3  # the prior average is blind to it
    assert abs(float(r2[1])) > 1e-2  # the first Legendre coefficient is not


def test_moment_solve_zeroes_every_legendre_residual():
    """The whole rank-2K ask is reachable on an MLP head: the solve collapses all 2K residuals, so
    n(rho) and <E>(rho) match the target's first K Legendre coefficients each. The chord-Newton is
    second order, so the floor is the quadratic remainder, not machine epsilon.

    moment_rcond is a RELATIVE eigenfilter on the 2K x 2K Gram, and higher Legendre coefficients
    genuinely carry less leverage -- the shipped 1e-6 (tuned for the 2x2 (n, <E>) pair) drops them
    and leaves their residual unpinned, which is why the rho configs lower it."""
    K, Ns = 3, 96
    y = torch.linspace(0.05, 6.0, Ns)
    p, rho = _rho_particle(Ns=Ns)
    q, E = _inputs(p, rho, y)
    g = p.fit_quantity(rho, y).reshape(-1).detach()
    # a rho-dependent scale AND a rho-dependent energy tilt, so both row families have work to do
    r = rho.reshape(-1)
    t = g * (1.0 + 0.02 * r + 0.01 * r**2) * (1.0 + 0.01 * r * torch.tanh(E - E.mean()))

    s = _stepper(
        p,
        MockBath(const=0.0),
        solver=GramEighSolver(rcond=1e-12, diag_shift=1e-8),  # Np >> Ns: the MLP-head regime
        pin_number=True,
        pin_energy=True,
        moment_rho_order=K,
        moment_rcond=1e-10,
    )
    phi = legendre_features(rho, K)
    tg0 = s._moment_targets(p, y, q, t, phi=phi)
    before = float(s._moment_state(p, rho, y, q, tg0, phi=phi)[0].abs().max())

    channels = _run_moment_solve(s, rho, [y], [t])

    tg = s._moment_targets(p, y, q, t, phi=phi)
    resid = s._moment_state(p, rho, y, q, tg, phi=phi)[0]
    assert resid.shape == (2 * K,)
    assert channels[0].rank == 2 * K
    assert before > 1e-3  # the ask was real
    assert float(resid.abs().max()) < 1e-6 * before
    assert s._mom_skipped[0] is False


def test_a_tight_gram_filter_drops_the_high_order_rows():
    """The graceful-degradation path, made explicit: at the shipped moment_rcond the top Legendre
    rows fall below the relative eigenfilter, so the channel loses rank and their residual survives.
    That is a calibration fact about K > 1, not a solver failure."""
    K, Ns = 3, 96
    y = torch.linspace(0.05, 6.0, Ns)
    p, rho = _rho_particle(Ns=Ns)
    q, E = _inputs(p, rho, y)
    g = p.fit_quantity(rho, y).reshape(-1).detach()
    r = rho.reshape(-1)
    t = g * (1.0 + 0.02 * r + 0.01 * r**2) * (1.0 + 0.01 * r * torch.tanh(E - E.mean()))

    def rank_at(rcond):
        p_i, rho_i = _rho_particle(Ns=Ns)  # same seed -> same start
        s = _stepper(
            p_i,
            MockBath(const=0.0),
            solver=GramEighSolver(rcond=1e-12, diag_shift=1e-8),
            pin_number=True,
            pin_energy=True,
            moment_rho_order=K,
            moment_rcond=rcond,
        )
        return _run_moment_solve(s, rho_i, [y], [t])[0].rank

    assert rank_at(1e-6) < 2 * K
    assert rank_at(1e-10) == 2 * K


def test_pins_off_with_rho_order_above_one_is_not_a_crash(Ns=32, K=3):
    """Both pins off leaves _moment_functionals with nothing to build, so m_t is None. The K>1 path
    still forms phi, and it used to evaluate `None - None` there. It must yield an empty residual."""
    y = torch.linspace(0.05, 6.0, Ns)
    p, rho = _rho_particle(Ns=Ns)
    q, _ = _inputs(p, rho, y)
    t = p.fit_quantity(rho, y).reshape(-1).detach()

    s = _stepper(p, MockBath(const=0.0), pin_number=False, pin_energy=False, moment_rho_order=K)
    phi = legendre_features(rho, K)
    r, n, e, worst = s._moment_state(p, rho, y, q, s._moment_targets(p, y, q, t, phi=phi), phi=phi)
    assert r.numel() == 0
    assert math.isfinite(n) and math.isfinite(e)
    assert worst == 0.0
