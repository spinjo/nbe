"""The exact entropy reference for the EM temperature (experiments/neff/analytic.py)."""

import math

import pytest

from experiments.neff.analytic import (
    T_EM_ASYMPTOTE,
    em_asymptote,
    em_temperature_entropy,
    make_electron,
)
from experiments.neff.experiment_thermalscalar import ThermalScalarEMParticle
from experiments.neff.qed import C4, C5, E_SQ
from tests.experiments.conftest import DOFS_E, ME, PHI_AP, em_particle, hermgauss_em_kwargs


def _ref_electron():
    return make_electron(ME, ME, DOFS_E, num_quad=64, quadrature="hermgauss")


def test_entropy_reference_rises_from_T0_to_asymptote():
    el = _ref_electron()
    assert em_temperature_entropy(el, -2.0, logx0=-2.0, dofs_g=2, T0=1.0) == pytest.approx(
        1.0, abs=1e-12
    )
    prev = 0.0
    for logx in [-8.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]:
        T = em_temperature_entropy(el, logx, logx0=-8.0, dofs_g=2, T0=1.0)
        assert T >= prev - 1e-12
        prev = T
    assert abs(prev - T_EM_ASYMPTOTE) < 1e-7


@pytest.mark.parametrize("qed_order, dneff", [(2, 1.057e-2), (3, 9.626e-3)])
def test_entropy_reference_tracks_qed_eos(qed_order, dneff):
    """Otherwise the solver meter max|T_EM - T_ref| would read the QED physics."""
    el = _ref_electron()
    kw = dict(logx0=-8.0, dofs_g=2, T0=1.0)
    assert em_particle(num_quad=64).qed_eos_reference() is None
    qed = em_particle(num_quad=64, qed_order=qed_order).qed_eos_reference()
    T_qed = em_temperature_entropy(el, 4.0, **kw, qed=qed)
    got = -12.0 * (T_qed - T_EM_ASYMPTOTE) / T_EM_ASYMPTOTE
    assert got == pytest.approx(dneff, rel=1e-3)


def test_entropy_reference_carries_kept_qed_constant():
    """Kept c_4, c_5 stay in the photon gas and shift the late T_EM by (1+delta)^(-1/3)."""
    el = _ref_electron()
    kw = dict(logx0=-8.0, dofs_g=2, T0=1.0)
    kept = em_particle(num_quad=64, qed_order=5).qed_eos_reference()
    delta = C4 * E_SQ**2 + C5 * E_SQ**2.5

    def dropped_late(T, m):
        rho, P = kept(T, m)
        if float(m / T) < 1.0:
            return rho, P
        P0 = math.pi**2 / 45 * delta * T**4
        return rho - 3 * P0, P - P0

    a_kept, a_dropped = em_asymptote(el, **kw, qed=kept), em_asymptote(el, **kw, qed=dropped_late)
    assert a_kept / a_dropped == pytest.approx((1 + delta) ** (-1 / 3), rel=1e-9)
    assert em_temperature_entropy(el, 4.0, **kw, qed=kept) == pytest.approx(a_kept, rel=1e-10)


def test_entropy_reference_tracks_thermalscalar_eos():
    electron = _ref_electron()
    kw = dict(logx0=-4.6, dofs_g=2, T0=1.0)
    extra = ThermalScalarEMParticle(**hermgauss_em_kwargs(), extra_species=PHI_AP).extra_reference()
    a_sm = em_asymptote(electron, **kw)
    a_ts = em_asymptote(electron, **kw, extra=extra)
    # finite-x0 electron mass moves the SM asymptote off (11/4)^(1/3)
    assert a_sm == pytest.approx(T_EM_ASYMPTOTE, rel=1e-4)
    assert a_sm != T_EM_ASYMPTOTE
    # A' is still semi-relativistic at x0, so (21/4)^(1/3) is an upper bound
    assert a_sm < a_ts < (21.0 / 4.0) ** (1.0 / 3.0)
    T_end = em_temperature_entropy(electron, 4.0, **kw, extra=extra)
    assert T_end < a_ts
    assert T_end == pytest.approx(a_ts, rel=1e-10)

    # bosonic dofs that never decouple reach the bound
    light = [
        {"dofs": 2, "mass": 1e-3, "r_scaled": False},
        {"dofs": 3, "mass": 2e-3, "r_scaled": False},
    ]
    extra = ThermalScalarEMParticle(**hermgauss_em_kwargs(), extra_species=light).extra_reference()
    T_end = em_temperature_entropy(electron, 20.0, **kw, extra=extra)
    assert T_end == pytest.approx((21.0 / 4.0) ** (1.0 / 3.0), rel=2e-4)
