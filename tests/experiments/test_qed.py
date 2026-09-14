"""Finite-T QED EoS corrections: moment accuracy, a Bessel oracle, and rho = T dP/dT - P."""

import math

import pytest
import torch

from beans.bessel import bessel_z2k2, bessel_zk1
from beans.quadrature import get_nodes_weights
from experiments.neff.qed import (
    C4,
    C5,
    E_FIVE,
    E_FOUR,
    E_SQ,
    make_qed_nodes,
    qed_correction,
    qed_moments,
    thermal_mass2,
)

NUM_1D = 64
NUM_2D = 64

# (tau, d1, d2, L0, L1) from adaptive scipy quadrature. The 1D columns are good to ~1e-9, the L
# columns only to ~1e-6 (nested adaptive) -- do not pin tighter.
REFERENCE = {
    0.1: (1.649590846e-1, 3.328272668e-1, 9.994928558e-1, 4.757254230e-1, 9.926687664e-1),
    0.5: (1.442009237e-1, 3.209976409e-1, 9.870209768e-1, 2.928805637e-1, 7.927526709e-1),
    1.0: (1.100092387e-1, 2.875943452e-1, 9.452898331e-1, 1.356166776e-1, 4.936425604e-1),
    2.0: (5.432300731e-2, 1.928216638e-1, 7.703923016e-1, 2.330855412e-2, 1.328916084e-1),
    5.0: (4.088636740e-3, 2.678701582e-2, 1.818751926e-1, 6.793149630e-5, 8.105622095e-4),
    10.0: (3.778971993e-5, 4.358671979e-4, 5.086394775e-3, 3.164488201e-9, 6.955093775e-8),
}


def _nodes(use_hermgauss=True, num_1d=NUM_1D, num_2d=NUM_2D):
    zeta, zeta_w = get_nodes_weights(num_1d, use_hermgauss=use_hermgauss)
    return (zeta, zeta_w) + make_qed_nodes(num_2d)


def _moments(w, **kw):
    return qed_moments(torch.tensor(float(w)), *_nodes(**kw))


# --- exact limits -------------------------------------------------------------------------------
def test_massless_anchors():
    """As w -> 0 the moments reach their exact massless values tau = 1/6, d1 = 1/3, d2 = 1."""
    # laggauss: at w = 0 the sqrt(zeta (zeta + 2w)) branch degenerates to a polynomial, which
    # Laguerre integrates exactly while the folded-Hermite rule built for that branch does not
    tau, d1, d2, _, _ = _moments(1e-6, use_hermgauss=False)
    assert float(tau) == pytest.approx(1 / 6, rel=1e-8)
    assert float(d1) == pytest.approx(1 / 3, rel=1e-8)
    assert float(d2) == pytest.approx(1.0, rel=1e-8)


def test_massless_corrections_are_traceless():
    """At m = 0 every correction is a pure T^4, so rho = 3 P at both orders."""
    for order in (2, 3):
        rho, P = qed_correction(
            torch.tensor(1.0), torch.tensor(1e-8), order, *_nodes(use_hermgauss=False)
        )
        assert float(rho) == pytest.approx(3 * float(P), rel=1e-8)


# --- pinned reference values --------------------------------------------------------------------
@pytest.mark.parametrize(
    "use_hermgauss,cols,tol",
    [(True, 5, (1e-8, 1e-8, 1e-8, 1e-5, 1e-5)), (False, 3, (1e-3, 1e-3, 1e-3))],
    ids=["hermgauss", "laggauss"],
)
@pytest.mark.parametrize("w", sorted(REFERENCE))
def test_moments_match_reference(w, use_hermgauss, cols, tol):
    """Both quadrature rules reproduce the scipy reference moments, each to its own accuracy."""
    # the folded zeta = u^2 hermgauss nodes resolve the sqrt(zeta (zeta + 2w)) phase-space branch
    # spectrally, so they carry the L columns too; classical Gauss-Laguerre converges only
    # algebraically against that branch, hence the looser guard on its three 1D columns
    got = _moments(w, use_hermgauss=use_hermgauss)[:cols]
    for value, ref, rel in zip(got, REFERENCE[w][:cols], tol, strict=True):
        assert float(value) == pytest.approx(ref, rel=rel)


# --- independent oracle: the alternating modified-Bessel series ---------------------------------
def _bessel_moments(w, terms=400):
    # f = sum_k (-1)^{k+1} e^{-k E/T} and D_(n) = (-T d/dE)^n f give D_(n) = sum_k (-1)^{k+1} k^n
    # e^{-k E/T}; each term closes into K_1/K_2.
    k = torch.arange(1, terms + 1, dtype=torch.float64)
    sign = (-1.0) ** (k + 1)
    w = torch.tensor(float(w))
    zk1, z2k2 = bessel_zk1(k * w), bessel_z2k2(k * w)
    pref = 2 / math.pi**2
    return (
        pref * (sign * zk1 / k**2).sum(),
        pref * (sign * z2k2 / k**2).sum(),
        pref * (sign * (3 * z2k2 / k**2 + w**2 * zk1)).sum(),
    )


@pytest.mark.parametrize("w", [0.5, 1.0, 5.0])
def test_1d_moments_match_bessel_series(w):
    """The three 1D moments match an independent modified-Bessel series for the same integrals."""
    got = _moments(w)[:3]
    for value, ref in zip(got, _bessel_moments(w), strict=True):
        assert float(value) == pytest.approx(float(ref), rel=1e-10)


# --- the decisive test: thermodynamic consistency ------------------------------------------------
@pytest.mark.parametrize("order", [2, 3, 4, 5])
@pytest.mark.parametrize("w", [0.3, 1.0, 3.0, 8.0])
@pytest.mark.parametrize("damp", [False, True])
def test_rho_equals_T_dP_dT_minus_P(order, w, damp):
    """rho and P satisfy the thermodynamic identity, exact for the continuum expressions."""
    # any error in a coefficient, in the Delta hierarchy, or in the 2D scheme's claim that
    # L1 = T^2 dL0/dT shows up here, with quadrature error as the only residual. It is also the one
    # check on the w dP/dw half of every order's pair, which qed.py writes out analytically.
    if order < 4 and not damp:
        pytest.skip("the constants only enter from O(e^4)")
    nodes = _nodes()
    mass = torch.tensor(float(w))
    T = torch.tensor(1.0, requires_grad=True)
    rho, P = qed_correction(T, mass, order, *nodes, damp_constants=damp)
    (dP_dT,) = torch.autograd.grad(P, T, create_graph=False, retain_graph=True)
    assert float(rho.detach()) == pytest.approx(float((T * dP_dT - P).detach()), rel=1e-9)


# --- O(e^4) and O(e^5): EJLS 2511.04747 (D.41)-(D.44) --------------------------------------------
def _order_increment(order, w, damp=True, nodes=None):
    """(rho, P) of `order` alone, i.e. minus everything below it."""
    nodes = nodes or _nodes()
    T, mass = torch.tensor(1.0), torch.tensor(float(w))
    hi = qed_correction(T, mass, order, *nodes, damp_constants=damp)
    lo = qed_correction(T, mass, order - 1 if order == 5 else 3, *nodes, damp_constants=damp)
    return tuple(float(a - b) for a, b in zip(hi, lo, strict=True))


@pytest.mark.parametrize("order,const", [(4, C4 * E_FOUR), (5, C5 * E_FIVE)])
def test_the_massless_constant_is_all_that_survives_at_low_T(order, const):
    """At T << m_e only EJLS's constant is left; damping decides if it survives."""
    # kept, the massless value stands forever (their treatment); damped, it goes with the e+-
    rho0, P0 = _order_increment(order, 40.0, damp=False)
    assert P0 == pytest.approx(math.pi**2 / 45 * const, rel=1e-9)
    assert rho0 == pytest.approx(3 * P0, rel=1e-9)  # a constant pressure is a pure T^4
    # and it is not negligible against the photon energy density the N_eff readout divides by
    assert abs(rho0) / (math.pi**2 / 15) > 1e-6
    assert abs(_order_increment(order, 40.0, damp=True)[0]) < 1e-12 * abs(rho0)


def test_the_high_orders_carry_a_trace_anomaly_at_high_T():
    """From O(e^4) on rho - 3P stays nonzero at T >> m_e, so rho and P are returned separately."""
    # EJLS section 4: the RG logs make the pressure depend on T beyond T^4. laggauss again, since
    # w -> 0 is where the folded-Hermite rule is weakest.
    rho, P = _order_increment(4, 1e-6, damp=False, nodes=_nodes(use_hermgauss=False))
    # rho - 3P = -w dP/dw -> -(-e^2/(6 pi^2)) p~^(2)_/ln(0), the ln w term's own derivative
    want = -(E_SQ / (6 * math.pi**2)) * (-5 * E_SQ / 288)
    assert rho - 3 * P == pytest.approx(-want, rel=1e-6)
    assert abs(rho - 3 * P) > 1e-3 * abs(rho)


@pytest.mark.parametrize("w", [0.1, 1.0])
def test_the_fifth_order_increment_stays_below_the_fourth(w):
    """O(e^5) is smaller than O(e^4), and O(e^4) sits inside a loose delta-g_eff band."""
    # a term e^n c_n in EJLS eq. 4.1 adds delta_g = 2 e^n c_n while the plasma is relativistic
    scale = 2 * 45 / math.pi**2  # P/T^4 -> delta g_eff
    d4 = abs(_order_increment(4, w)[1]) * scale
    d5 = abs(_order_increment(5, w)[1]) * scale
    assert 1e-6 < d4 < 3e-4, (w, d4)
    assert d5 < d4, (w, d5)


def test_log_kernel_prefactor_is_pinned():
    """The e^2 w^2/(4 pi^4) log-kernel prefactor is pinned at w = 1 by the reference moments."""
    # the thermodynamic identity cannot see this coefficient: rho = T dP/dT - P is invariant under a
    # common rescale of the P and rho log terms, and the massless anchor kills the term as w^2. At
    # w = 1 the expected P^(2) follows from the reference moments alone, independent of this
    # module's own quadrature.
    tau, _, _, L0, _ = REFERENCE[1.0]
    no_log = -(E_SQ / 12) * tau - (E_SQ / 8) * tau**2
    want = no_log + E_SQ / (4 * math.pi**4) * L0
    _, P = qed_correction(torch.tensor(1.0), torch.tensor(1.0), 2, *_nodes())
    assert float(P) == pytest.approx(want, rel=1e-7)
    assert abs(no_log - float(P)) > 1e-2 * abs(float(P))  # the pin really does resolve that term


# --- differentiability / composition constraints -------------------------------------------------
def test_vmap_and_grad_compose():
    """The correction survives vmap and autograd, both of which EMParticle's natgrad solve needs."""
    nodes = _nodes(num_1d=32, num_2d=32)
    T = torch.linspace(0.9, 1.3, 4, requires_grad=True)
    mass = torch.linspace(0.2, 3.0, 4)

    def rho_of(t, m):
        return qed_correction(t, m, 3, *nodes)[0]

    rho = torch.func.vmap(rho_of)(T, mass)
    assert rho.shape == (4,) and torch.isfinite(rho).all()
    (grad,) = torch.autograd.grad(rho.sum(), T)
    assert torch.isfinite(grad).all() and (grad != 0).all()
    # forward-over-batch too (the Jacobian path)
    jac = torch.func.vmap(torch.func.grad(rho_of))(T.detach(), mass)
    torch.testing.assert_close(jac, grad, rtol=1e-10, atol=0)


@pytest.mark.parametrize("order", [3, 4, 5])
def test_deep_nonrelativistic_tail_is_finite(order):
    """Deep in the nonrelativistic tail every moment underflows without producing a NaN gradient."""
    # the O(e^3) sqrt(d1) and, from O(e^4), the mass profile both differentiate to 0 * inf in their
    # naive forms, on exactly the autograd path the T_EM Newton solve takes at every step
    T = torch.tensor(1.0, requires_grad=True)
    rho, P = qed_correction(T, torch.tensor(700.0), order, *_nodes())
    assert abs(float(rho.detach())) < 1e-300 and abs(float(P.detach())) < 1e-300
    (grad,) = torch.autograd.grad(rho, T)
    assert torch.isfinite(grad).all()


@pytest.mark.parametrize("w", [0.01, 0.1, 1.0, 3.0, 10.0])
def test_shipped_2d_node_count_is_converged(w):
    """The shipped qed_num_quad_2d = 32 already matches a much finer 2D log-kernel grid."""
    # the 2D field is the whole cost of the correction, so pin what that node count buys
    T, mass = torch.tensor(1.0), torch.tensor(float(w))
    zeta, zeta_w = get_nodes_weights(NUM_1D, use_hermgauss=True)
    ref, _ = qed_correction(T, mass, 3, zeta, zeta_w, *make_qed_nodes(256))
    got, _ = qed_correction(T, mass, 3, zeta, zeta_w, *make_qed_nodes(32))
    assert float(got) == pytest.approx(float(ref), rel=1e-6)


@pytest.mark.parametrize("w", [0.01, 0.1, 1.0, 3.0, 10.0])
def test_shipped_1d_node_count_is_converged(w):
    """The shipped electron_particle.num_quad = 64 already matches a much finer 1D rule."""
    # EMParticle hands qed_correction its own EM source nodes, so the count is neff.yaml's, not
    # this module's; w -> 0 is the worst corner for the folded-Hermite rule.
    T, mass = torch.tensor(1.0), torch.tensor(float(w))
    nodes_2d = make_qed_nodes(32)
    ref = qed_correction(T, mass, 3, *get_nodes_weights(128, use_hermgauss=True), *nodes_2d)
    got = qed_correction(T, mass, 3, *get_nodes_weights(64, use_hermgauss=True), *nodes_2d)
    for value, reference in zip(got, ref, strict=True):  # (rho, P)
        assert float(value) == pytest.approx(float(reference), rel=1e-4)


def test_corrections_are_degree_four_homogeneous():
    """rho(T, m) = T^4 fn(m/T), which the comoving evaluation in EMParticle relies on."""
    nodes = _nodes()
    rho1, P1 = qed_correction(torch.tensor(1.0), torch.tensor(1.5), 3, *nodes)
    lam = 1.7
    rho2, P2 = qed_correction(torch.tensor(lam), torch.tensor(1.5 * lam), 3, *nodes)
    assert float(rho2) == pytest.approx(lam**4 * float(rho1), rel=1e-12)
    assert float(P2) == pytest.approx(lam**4 * float(P1), rel=1e-12)


# --- EJLS Table III -----------------------------------------------------------------------------
# p_em^(n) [MeV^4] at m_e = 0.51099895 MeV as printed in EJLS 2511.04747 Table III (constants kept):
# T -> ((p^(2) non-log, p^(2) log), p^(3), p^(4), p^(5))
EJLS_TABLE_III = {
    1.0: ((-1.33e-3, 1.77e-5), 1.34e-4, -4.33e-6, -1.81e-7),
    10.0: ((-1.59e1, 3.04e-3), 1.42, -1.02e-1, 5.89e-3),
}


def _printed(x):
    """One unit in the third significant digit: the printed rounding plus quadrature headroom."""
    return 10 ** (math.floor(math.log10(abs(x))) - 2)


@pytest.mark.parametrize("T", sorted(EJLS_TABLE_III))
def test_orders_reproduce_ejls_table_iii(T):
    """With kept constants each order's pressure increment is EJLS's to the printed digits."""
    (p2_nonlog, p2_log), *higher = EJLS_TABLE_III[T]
    temperature, mass = torch.tensor(T), torch.tensor(0.51099895)
    pressure = [
        float(qed_correction(temperature, mass, order, *_nodes(), damp_constants=False)[1])
        for order in (2, 3, 4, 5)
    ]
    assert pressure[0] == pytest.approx(
        p2_nonlog + p2_log, abs=_printed(p2_nonlog) + _printed(p2_log)
    )
    increments = (pressure[i + 1] - pressure[i] for i in range(3))
    for got, ref in zip(increments, higher, strict=True):
        assert got == pytest.approx(ref, abs=_printed(ref))


def test_damping_is_the_non_log_two_loop_shape():
    """damp_constants multiplies c_4 by p~^(2)_/ln(w)/p~^(2)_/ln(0) to the first power."""
    T, mass = torch.tensor(1.0), torch.tensor(3.0)
    tau = qed_moments(mass / T, *_nodes())[0]
    damping = float((-(E_SQ / 12) * tau - (E_SQ / 8) * tau**2) / (-5 * E_SQ / 288))
    damped, kept = (
        float(qed_correction(T, mass, 4, *_nodes(), damp_constants=damp)[1])
        for damp in (True, False)
    )
    c4 = C4 * E_FOUR * math.pi**2 / 45
    assert damped - kept == pytest.approx(c4 * (damping - 1), rel=1e-10)


# --- the thermal electron mass (B21 type (a)) -----------------------------------------------------


def test_thermal_mass_massless_limit_is_the_asymptotic_mass():
    """dm^2 -> e^2 T^2/4 at m_e -> 0: the photon loop's e^2 T^2/6 plus the e+- loop's e^2 T^2/12."""
    # laggauss, as in test_massless_anchors: exact at w = 0, where the folded-Hermite rule is not
    zeta, zeta_w = _nodes(use_hermgauss=False)[:2]
    T = torch.tensor([0.5, 1.0, 3.0])
    got = thermal_mass2(T, torch.zeros_like(T), zeta, zeta_w)
    torch.testing.assert_close(got, E_SQ * T**2 / 4, rtol=1e-8, atol=0.0)


@pytest.mark.parametrize("w", [0.3, 1.0, 3.0])
def test_thermal_mass_matches_fortepiano_dme2_nolog(w):
    """FortEPiaNO's dme2_nolog = 2 alpha [pi z^2/3 + (2/pi) int dk k^2 f(E)/E] at z = 1, x = w, on
    an independent fine trapezoid."""
    k = torch.linspace(0.0, 60.0, 2_000_001, dtype=torch.float64)
    E = (k * k + w * w).sqrt()
    integral = float(torch.trapezoid(k * k / E * torch.sigmoid(-E), k))
    alpha = E_SQ / (4 * math.pi)
    want = 2 * alpha * (math.pi / 3 + 2 / math.pi * integral)
    zeta, zeta_w = _nodes()[:2]
    got = float(thermal_mass2(torch.tensor(1.0), torch.tensor(w), zeta, zeta_w))
    assert got == pytest.approx(want, rel=1e-8)


def test_thermal_mass_is_degree_two_homogeneous():
    """Comoving T and mass go in directly: dm^2(lambda T, lambda m) = lambda^2 dm^2(T, m)."""
    zeta, zeta_w = _nodes()[:2]
    T, m = torch.tensor([0.7, 1.3]), torch.tensor([0.5, 2.0])
    base = thermal_mass2(T, m, zeta, zeta_w)
    for lam in (0.1, 4.0):
        torch.testing.assert_close(thermal_mass2(lam * T, lam * m, zeta, zeta_w), lam**2 * base)
