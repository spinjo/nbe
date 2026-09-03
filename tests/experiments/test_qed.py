"""Finite-T QED EoS corrections: moment accuracy, an independent Bessel oracle, and the
thermodynamic identity rho = T dP/dT - P (which validates every coefficient at once)."""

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
    return qed_moments(torch.tensor(1.0), torch.tensor(float(w)), *_nodes(**kw))


# --- exact limits -------------------------------------------------------------------------------
def test_massless_anchors():
    # w -> 0: tau -> 1/6, d1 -> 1/3, d2 -> 1 exactly, and the log term drops out as w^2. Checked on
    # laggauss: at w=0 the sqrt(zeta (zeta+2w)) branch degenerates to a polynomial, which Laguerre
    # integrates exactly while the folded-Hermite rule (built for the branch) is ~1e-5 here.
    tau, d1, d2, L0, _ = _moments(1e-6, use_hermgauss=False)
    assert float(tau) == pytest.approx(1 / 6, rel=1e-8)
    assert float(d1) == pytest.approx(1 / 3, rel=1e-8)
    assert float(d2) == pytest.approx(1.0, rel=1e-8)
    P2_hat = -(E_SQ / 12) * tau - (E_SQ / 8) * tau**2 + E_SQ / (4 * math.pi**4) * 1e-12 * L0
    assert float(P2_hat) == pytest.approx(-5 * E_SQ / 288, rel=1e-8)


def test_massless_corrections_are_traceless():
    # at m = 0 every correction is a pure T^4, so rho = 3 P for both orders.
    for order in (2, 3):
        rho, P = qed_correction(
            torch.tensor(1.0), torch.tensor(1e-8), order, *_nodes(use_hermgauss=False)
        )
        assert float(rho) == pytest.approx(3 * float(P), rel=1e-8)


# --- pinned reference values --------------------------------------------------------------------
@pytest.mark.parametrize("w", sorted(REFERENCE))
def test_moments_match_reference_hermgauss(w):
    # the production rule (config/neff.yaml sets quadrature=hermgauss): the folded zeta=u^2 nodes
    # resolve the sqrt(zeta (zeta+2w)) phase-space branch spectrally.
    got = _moments(w, use_hermgauss=True)
    for value, ref, tol in zip(got, REFERENCE[w], (1e-8, 1e-8, 1e-8, 1e-5, 1e-5), strict=True):
        assert float(value) == pytest.approx(ref, rel=tol)


@pytest.mark.parametrize("w", sorted(REFERENCE))
def test_moments_match_reference_laggauss(w):
    # classical Gauss-Laguerre converges only algebraically against the same sqrt branch (~1e-4 at
    # 64 nodes) -- the documented reason the neff configs force hermgauss. Still far inside the
    # accuracy the QED terms need, so guard it loosely rather than not at all.
    got = _moments(w, use_hermgauss=False)
    for value, ref in zip(got[:3], REFERENCE[w][:3], strict=True):
        assert float(value) == pytest.approx(ref, rel=1e-3)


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
    got = _moments(w)[:3]
    for value, ref in zip(got, _bessel_moments(w), strict=True):
        assert float(value) == pytest.approx(float(ref), rel=1e-10)


# --- the decisive test: thermodynamic consistency ------------------------------------------------
@pytest.mark.parametrize("order", [2, 3, 4, 5])
@pytest.mark.parametrize("w", [0.3, 1.0, 3.0, 8.0])
@pytest.mark.parametrize("k", [0, 1, 2])
def test_rho_equals_T_dP_dT_minus_P(order, w, k):
    # exact for the continuum expressions, so any error in a coefficient, in the Delta hierarchy, or
    # in the 2D scheme's claim that L1 = T^2 dL0/dT shows up here. Residual = quadrature error only.
    # At O(e^4)/O(e^5) it is also the ONLY check on tau dp/dtau, which those orders reconstruct from
    # beans' own (rho, P) pairs rather than from EJLS's special functions j and k.
    if order < 4 and k:
        pytest.skip("the profile only enters from O(e^4)")
    nodes = _nodes()
    mass = torch.tensor(float(w))
    T = torch.tensor(1.0, requires_grad=True)
    rho, P = qed_correction(T, mass, order, *nodes, profile_power=k)
    (dP_dT,) = torch.autograd.grad(P, T, create_graph=False, retain_graph=True)
    assert float(rho.detach()) == pytest.approx(float((T * dP_dT - P).detach()), rel=1e-9)


# --- O(e^4) and O(e^5): EJLS 2511.04747 (D.41)-(D.44) --------------------------------------------
def _order_increment(order, w, k=1, nodes=None):
    """(rho, P) of `order` alone, i.e. minus everything below it."""
    nodes = nodes or _nodes()
    T, mass = torch.tensor(1.0), torch.tensor(float(w))
    hi = qed_correction(T, mass, order, *nodes, profile_power=k)
    lo = qed_correction(T, mass, order - 1 if order == 5 else 3, *nodes, profile_power=k)
    return tuple(float(a - b) for a, b in zip(hi, lo, strict=True))


@pytest.mark.parametrize("order,const", [(4, C4 * E_FOUR), (5, C5 * E_FIVE)])
def test_the_massless_constant_is_all_that_survives_at_low_T(order, const):
    """At T << m_e the e+- are gone, so p~^(2) and p~^(3) -- and with them both RG log terms -- die.
    What is left is EJLS's constant, and whether it survives is exactly the profile question: k = 0
    leaves the massless value standing forever (their treatment), k >= 1 damps it away."""
    rho0, P0 = _order_increment(order, 40.0, k=0)
    assert P0 == pytest.approx(math.pi**2 / 45 * const, rel=1e-9)
    assert rho0 == pytest.approx(3 * P0, rel=1e-9)  # a constant pressure is a pure T^4
    # ... and it is not small: as a share of the photon energy density it is a 1e-5 offset that
    # never goes away, on a readout that divides by the ideal rho_gamma
    assert abs(rho0) / (math.pi**2 / 15) > 1e-6
    for k in (1, 2):
        assert abs(_order_increment(order, 40.0, k=k)[0]) < 1e-12 * abs(rho0)


def test_the_high_orders_carry_a_trace_anomaly_at_high_T():
    """EJLS §4: from O(e^4) on, rho - 3P is nonzero even for T >> m_e, because the RG logs make the
    pressure depend on T beyond T^4. It is why `qed_correction` must return rho and P separately."""
    # laggauss: at w -> 0 the sqrt branch degenerates to a polynomial and the folded-Hermite
    # rule built for that branch is ~1e-5 off here (see test_massless_anchors)
    rho, P = _order_increment(4, 1e-6, k=0, nodes=_nodes(use_hermgauss=False))
    # rho - 3P = -tau p' -> -(-e^2/(6 pi^2)) p~^(2)_/ln(0), the ln tau term's own derivative
    want = -(E_SQ / (6 * math.pi**2)) * (-5 * E_SQ / 288)
    assert rho - 3 * P == pytest.approx(-want, rel=1e-6)
    assert abs(rho - 3 * P) > 1e-3 * abs(rho)


def test_the_high_orders_are_a_1e_5_class_effect_where_decoupling_happens():
    """Sizes in the delta-g_eff units of the instantaneous-decoupling estimate: a term e^n c_n in
    EJLS eq. 4.1 adds delta_g = 2 e^n c_n while the plasma is relativistic. O(e^4) is a few 1e-5
    and O(e^5) a few 1e-6, both above beans' solver bar."""
    scale = 2 * 45 / math.pi**2  # P/T^4 -> delta g_eff
    for w, lo4, hi4, hi5 in ((0.1, 1e-5, 3e-4, 3e-5), (1.0, 1e-6, 1e-4, 1e-5)):
        d4 = abs(_order_increment(4, w)[1]) * scale
        d5 = abs(_order_increment(5, w)[1]) * scale
        assert lo4 < d4 < hi4, (w, d4)
        assert d5 < hi5 and d5 < d4, (w, d5)


def test_log_kernel_prefactor_is_pinned():
    # the e^2 w^2/(4 pi^4) prefactor is the one coefficient the identity above cannot see: rho =
    # T dP/dT - P is invariant under a COMMON rescale of the P and rho log terms, and the massless
    # anchor kills the term as w^2. Pin it at w=1, where the log term is 3.4% of P^(2), so 1e-7 here
    # catches a 3e-6 relative change. The expected value is the REFERENCE moments fed through the
    # coefficients of the module docstring -- independent of this module's own quadrature.
    _, P = qed_correction(torch.tensor(1.0), torch.tensor(1.0), 2, *_nodes())
    assert float(P) == pytest.approx(-9.474691953e-4, rel=1e-7)
    tau = REFERENCE[1.0][0]
    no_log = -(E_SQ / 12) * tau - (E_SQ / 8) * tau**2  # the same P^(2) with the log term dropped
    assert abs(no_log - float(P)) > 1e-2 * abs(float(P))  # the pin really does resolve that term


# --- differentiability / composition constraints -------------------------------------------------
def test_order_zero_is_exactly_zero():
    rho, P = qed_correction(torch.ones(3), torch.full((3,), 0.7), 0, *_nodes())
    assert torch.equal(rho, torch.zeros(3)) and torch.equal(P, torch.zeros(3))


def test_vmap_and_grad_compose():
    # EMParticle calls this inside torch.func.vmap(self) and the natgrad solve differentiates the
    # result, so both compositions must survive (no data-dependent control flow).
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


@pytest.mark.parametrize("order,k", [(3, 1), (4, 1), (5, 1), (5, 2)])
def test_deep_nonrelativistic_tail_is_finite(order, k):
    # Run A marches to x = 1e3, i.e. w ~ 700: every moment underflows and the O(e^3) sqrt(d1) must
    # not produce a NaN gradient. From O(e^4) the same underflow reaches the mass profile, whose
    # naive f**k form would differentiate to 0 * inf on exactly the autograd path the T_EM Newton
    # solve takes -- and it takes it at every step, not only in a diagnostic.
    T = torch.tensor(1.0, requires_grad=True)
    rho, P = qed_correction(T, torch.tensor(700.0), order, *_nodes(), profile_power=k)
    assert abs(float(rho.detach())) < 1e-300 and abs(float(P.detach())) < 1e-300
    (grad,) = torch.autograd.grad(rho, T)
    assert torch.isfinite(grad).all()


@pytest.mark.parametrize("w", [0.01, 0.1, 1.0, 3.0, 10.0])
def test_shipped_2d_node_count_is_converged(w):
    # config/neff.yaml ships qed_num_quad_2d=32; the 2D field is the whole cost of the correction, so
    # pin what that buys. The correction is ~1e-3 of rho_EM and moves N_eff by ~1e-2, so 1e-6 here is
    # ~1e-8 on N_eff -- against a Run A null floor of 3e-5.
    T, mass = torch.tensor(1.0), torch.tensor(float(w))
    zeta, zeta_w = get_nodes_weights(NUM_1D, use_hermgauss=True)
    ref, _ = qed_correction(T, mass, 3, zeta, zeta_w, *make_qed_nodes(256))
    got, _ = qed_correction(T, mass, 3, zeta, zeta_w, *make_qed_nodes(32))
    assert float(got) == pytest.approx(float(ref), rel=1e-6)


@pytest.mark.parametrize("w", [0.01, 0.1, 1.0, 3.0, 10.0])
def test_shipped_1d_node_count_is_converged(w):
    # the 1D rule is NOT this module's choice: EMParticle hands qed_correction its own EM source
    # nodes, so production runs on config/neff.yaml's num_quad=32 + quadrature=hermgauss, not the 64
    # the tests above use. Worst corner is w -> 0, where the folded-Hermite rule is weakest (see
    # test_massless_anchors): 3e-5 relative on P at w=0.01, which is ~1e-8 of rho_EM and ~1e-7 on
    # N_eff against a Run A null floor of 3e-5. Past w ~ 1 both columns sit at machine epsilon.
    T, mass = torch.tensor(1.0), torch.tensor(float(w))
    nodes_2d = make_qed_nodes(32)
    ref = qed_correction(T, mass, 3, *get_nodes_weights(128, use_hermgauss=True), *nodes_2d)
    got = qed_correction(T, mass, 3, *get_nodes_weights(32, use_hermgauss=True), *nodes_2d)
    for value, reference in zip(got, ref, strict=True):  # (rho, P)
        assert float(value) == pytest.approx(float(reference), rel=1e-4)


def test_corrections_are_degree_four_homogeneous():
    # rho(T, m) = T^4 fn(m/T): the comoving evaluation in EMParticle relies on this.
    nodes = _nodes()
    rho1, P1 = qed_correction(torch.tensor(1.0), torch.tensor(1.5), 3, *nodes)
    lam = 1.7
    rho2, P2 = qed_correction(torch.tensor(lam), torch.tensor(1.5 * lam), 3, *nodes)
    assert float(rho2) == pytest.approx(lam**4 * float(rho1), rel=1e-12)
    assert float(P2) == pytest.approx(lam**4 * float(P1), rel=1e-12)
