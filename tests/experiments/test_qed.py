"""Finite-T QED EoS corrections and the thermal electron mass."""

import math

import pytest
import torch

from beans.quadrature import get_nodes_weights
from experiments.neff.qed import (
    C4,
    C5,
    E_SQ,
    make_qed_nodes,
    qed_correction,
    qed_moments,
    thermal_mass2,
)

NUM_1D = 64
NUM_2D = 64

# (tau, d1, d2, L0, L1) from adaptive scipy quadrature: 1D columns good to ~1e-9, L columns ~1e-6
REFERENCE = {
    0.1: (1.649590846e-1, 3.328272668e-1, 9.994928558e-1, 4.757254230e-1, 9.926687664e-1),
    0.5: (1.442009237e-1, 3.209976409e-1, 9.870209768e-1, 2.928805637e-1, 7.927526709e-1),
    1.0: (1.100092387e-1, 2.875943452e-1, 9.452898331e-1, 1.356166776e-1, 4.936425604e-1),
    2.0: (5.432300731e-2, 1.928216638e-1, 7.703923016e-1, 2.330855412e-2, 1.328916084e-1),
    5.0: (4.088636740e-3, 2.678701582e-2, 1.818751926e-1, 6.793149630e-5, 8.105622095e-4),
    10.0: (3.778971993e-5, 4.358671979e-4, 5.086394775e-3, 3.164488201e-9, 6.955093775e-8),
}


def _nodes(use_hermgauss=True, num_1d=NUM_1D, num_2d=NUM_2D):
    return get_nodes_weights(num_1d, use_hermgauss=use_hermgauss), make_qed_nodes(num_2d)


def _moments(w, **kw):
    return qed_moments(torch.tensor(float(w)), *_nodes(**kw))


def test_massless_anchors():
    """tau = 1/6, d1 = 1/3, d2 = 1 at w -> 0; laggauss because it is exact on that branch."""
    tau, d1, d2, _, _ = _moments(1e-6, use_hermgauss=False)
    assert float(tau) == pytest.approx(1 / 6, rel=1e-8)
    assert float(d1) == pytest.approx(1 / 3, rel=1e-8)
    assert float(d2) == pytest.approx(1.0, rel=1e-8)


def test_massless_corrections_are_traceless():
    for order in (2, 3):
        rho, P = qed_correction(
            torch.tensor(1.0), torch.tensor(1e-8), order, *_nodes(use_hermgauss=False)
        )
        assert float(rho) == pytest.approx(3 * float(P), rel=1e-8)


@pytest.mark.parametrize(
    "use_hermgauss,cols,tol",
    [(True, 5, (1e-8, 1e-8, 1e-8, 1e-5, 1e-5)), (False, 3, (1e-3, 1e-3, 1e-3))],
    ids=["hermgauss", "laggauss"],
)
@pytest.mark.parametrize("w", sorted(REFERENCE))
def test_moments_match_reference(w, use_hermgauss, cols, tol):
    """Laguerre converges only algebraically on the sqrt(zeta (zeta + 2w)) branch: looser guard."""
    got = _moments(w, use_hermgauss=use_hermgauss)[:cols]
    for value, ref, rel in zip(got, REFERENCE[w][:cols], tol, strict=True):
        assert float(value) == pytest.approx(ref, rel=rel)


@pytest.mark.parametrize("order", [2, 3, 4, 5])
@pytest.mark.parametrize("w", [0.3, 3.0])
def test_rho_equals_T_dP_dT_minus_P(order, w):
    """Catches coefficient, Delta-hierarchy and L1 = T^2 dL0/dT errors, and the w dP/dw halves."""
    nodes = _nodes()
    mass = torch.tensor(float(w))
    T = torch.tensor(1.0, requires_grad=True)
    rho, P = qed_correction(T, mass, order, *nodes)
    (dP_dT,) = torch.autograd.grad(P, T, create_graph=False, retain_graph=True)
    assert float(rho.detach()) == pytest.approx(float((T * dP_dT - P).detach()), rel=1e-9)


def _order_increment(order, w, nodes=None):
    """(rho, P) of `order` alone, i.e. minus everything below it."""
    nodes = nodes or _nodes()
    T, mass = torch.tensor(1.0), torch.tensor(float(w))
    hi = qed_correction(T, mass, order, *nodes)
    lo = qed_correction(T, mass, order - 1 if order == 5 else 3, *nodes)
    return tuple(float(a - b) for a, b in zip(hi, lo, strict=True))


@pytest.mark.parametrize("order,const", [(4, C4 * E_SQ**2), (5, C5 * E_SQ**2.5)])
def test_only_massless_constant_survives_at_low_T(order, const):
    rho0, P0 = _order_increment(order, 40.0)
    assert P0 == pytest.approx(math.pi**2 / 45 * const, rel=1e-9)
    assert rho0 == pytest.approx(3 * P0, rel=1e-9)
    # not negligible against the photon energy density the N_eff readout divides by
    assert abs(rho0) / (math.pi**2 / 15) > 1e-6


def test_high_orders_carry_trace_anomaly():
    """EJLS section 4: rho - 3P = -w dP/dw from the ln w term, so rho and P are kept separate."""
    rho, P = _order_increment(4, 1e-6, nodes=_nodes(use_hermgauss=False))
    want = -(E_SQ / (6 * math.pi**2)) * (-5 * E_SQ / 288)
    assert rho - 3 * P == pytest.approx(-want, rel=1e-6)
    assert abs(rho - 3 * P) > 1e-3 * abs(rho)


def test_log_kernel_prefactor_is_pinned():
    """The thermodynamic identity is blind to a common rescale of the log terms; this pins it."""
    tau, _, _, L0, _ = REFERENCE[1.0]
    no_log = -(E_SQ / 12) * tau - (E_SQ / 8) * tau**2
    want = no_log + E_SQ / (4 * math.pi**4) * L0
    _, P = qed_correction(torch.tensor(1.0), torch.tensor(1.0), 2, *_nodes())
    assert float(P) == pytest.approx(want, rel=1e-7)
    assert abs(no_log - float(P)) > 1e-2 * abs(float(P))


@pytest.mark.parametrize("order", [3, 4, 5])
def test_deep_nonrelativistic_tail_is_finite(order):
    """sqrt(d1) and ln(w) on an underflowed p2 differentiate to 0 * inf in their naive forms."""
    T = torch.tensor(1.0, requires_grad=True)
    rho, P = qed_correction(T, torch.tensor(700.0), order, *_nodes())
    P0 = math.pi**2 / 45 * {3: 0.0, 4: C4 * E_SQ**2, 5: C4 * E_SQ**2 + C5 * E_SQ**2.5}[order]
    assert float(P.detach()) == pytest.approx(P0, rel=1e-12, abs=1e-300)
    assert float(rho.detach()) == pytest.approx(3 * P0, rel=1e-12, abs=1e-300)
    (grad,) = torch.autograd.grad(rho, T)
    assert torch.isfinite(grad).all()


@pytest.mark.parametrize("num_1d,num_2d,rel", [(128, 32, 1e-4), (64, 256, 1e-6)], ids=["1d", "2d"])
@pytest.mark.parametrize("w", [0.01, 1.0, 10.0])
def test_shipped_node_counts_are_converged(w, num_1d, num_2d, rel):
    """w -> 0 is folded-Hermite's worst case."""
    T, mass = torch.tensor(1.0), torch.tensor(float(w))
    shipped = qed_correction(T, mass, 3, *_nodes(num_1d=64, num_2d=32))
    fine = qed_correction(T, mass, 3, *_nodes(num_1d=num_1d, num_2d=num_2d))
    for value, reference in zip(shipped, fine, strict=True):
        assert float(value) == pytest.approx(float(reference), rel=rel)


# p_em^(n) [MeV^4] at m_e = 0.51099895 MeV, EJLS 2511.04747 Table III (constants kept):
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
    (p2_nonlog, p2_log), *higher = EJLS_TABLE_III[T]
    temperature, mass = torch.tensor(T), torch.tensor(0.51099895)
    pressure = [
        float(qed_correction(temperature, mass, order, *_nodes())[1]) for order in (2, 3, 4, 5)
    ]
    assert pressure[0] == pytest.approx(
        p2_nonlog + p2_log, abs=_printed(p2_nonlog) + _printed(p2_log)
    )
    increments = (pressure[i + 1] - pressure[i] for i in range(3))
    for got, ref in zip(increments, higher, strict=True):
        assert got == pytest.approx(ref, abs=_printed(ref))


def test_thermal_mass_massless_limit():
    """dm^2 -> e^2 T^2/4: the photon loop's e^2 T^2/6 plus the e+- loop's e^2 T^2/12."""
    nodes_1d = _nodes(use_hermgauss=False)[0]
    T = torch.tensor([0.5, 1.0, 3.0])
    got = thermal_mass2(T, torch.zeros_like(T), nodes_1d)
    torch.testing.assert_close(got, E_SQ * T**2 / 4, rtol=1e-8, atol=0.0)


@pytest.mark.parametrize("w", [0.3, 1.0, 3.0])
def test_thermal_mass_matches_fortepiano_dme2_nolog(w):
    """dme2_nolog = 2 alpha [pi z^2/3 + (2/pi) int dk k^2 f(E)/E] at z = 1, on a fine trapezoid."""
    k = torch.linspace(0.0, 60.0, 2_000_001, dtype=torch.float64)
    E = (k * k + w * w).sqrt()
    integral = float(torch.trapezoid(k * k / E * torch.sigmoid(-E), k))
    alpha = E_SQ / (4 * math.pi)
    want = 2 * alpha * (math.pi / 3 + 2 / math.pi * integral)
    got = float(thermal_mass2(torch.tensor(1.0), torch.tensor(w), _nodes()[0]))
    assert got == pytest.approx(want, rel=1e-8)


@pytest.mark.parametrize("degree", [4, 2], ids=["qed_correction", "thermal_mass2"])
def test_homogeneous_in_T_and_mass(degree):
    """The comoving evaluation in EMParticle relies on fn(T, m) = T^degree fn(1, m/T)."""
    nodes = _nodes()

    def fn(T, m):
        return qed_correction(T, m, 3, *nodes) if degree == 4 else (thermal_mass2(T, m, nodes[0]),)

    for T, m in ((1.0, 1.5), (0.7, 0.5), (1.3, 2.0)):
        base = fn(torch.tensor(T), torch.tensor(m))
        for lam in (0.1, 1.7, 4.0):
            scaled = fn(torch.tensor(lam * T), torch.tensor(lam * m))
            for got, want in zip(scaled, base, strict=True):
                assert float(got) == pytest.approx(lam**degree * float(want), rel=1e-12)
