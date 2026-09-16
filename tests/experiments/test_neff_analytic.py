"""The exact entropy reference for the EM temperature (experiments/neff/analytic.py)."""

import math

import pytest

from experiments.neff.analytic import (
    T_EM_ASYMPTOTE,
    em_asymptote,
    em_temperature_entropy,
    make_electron,
)
from experiments.neff.particle import BSMEMParticle
from experiments.neff.qed import C4, C5, E_FIVE, E_FOUR
from tests.experiments.conftest import DOFS_E, ME, em_kwargs, em_particle

# the paper's chi^2 minimum: phi at 10 MeV, A' at r = 2.01
PHI_AP = [{"dofs": 2, "mass": 10.0}, {"dofs": 3, "mass": 20.1}]


def _em_kwargs(qed_order=0, num_quad=64):
    return em_kwargs(quadrature="hermgauss", qed_order=qed_order, num_quad=num_quad)


def _ref_electron():
    return make_electron(ME, ME, DOFS_E, num_quad=64, quadrature="hermgauss")


def test_entropy_reference_asymptote():
    """T_EM rises with logx and lands on (11/4)^(1/3) once the electrons have annihilated."""
    el = _ref_electron()
    kw = dict(logx0=-8.0, me=ME, mass0=ME, dofs_g=2, T0=1.0, electron=el)
    prev = 0.0
    for logx in [-8.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]:
        T = em_temperature_entropy(logx, **kw)
        assert T >= prev - 1e-12
        prev = T
    assert abs(prev - T_EM_ASYMPTOTE) < 1e-7


def test_entropy_reference_x0_limit():
    """At x == x0 the conserved entropy is met at T0 exactly, with no rise yet."""
    el = _ref_electron()
    T = em_temperature_entropy(-2.0, logx0=-2.0, me=ME, mass0=ME, dofs_g=2, T0=1.0, electron=el)
    assert T == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("qed_order, dneff", [(2, 1.057e-2), (3, 9.626e-3)])
def test_entropy_reference_tracks_the_qed_eos(qed_order, dneff):
    """The QED corrections belong to the plasma entropy, so the reference has to carry them too."""
    # otherwise the solver meter max|T_EM - T_ref| reads the QED physics, not the discretization
    el = _ref_electron()
    kw = dict(logx0=-8.0, me=ME, mass0=ME, dofs_g=2, T0=1.0, electron=el)
    assert em_particle(num_quad=64).qed_eos_reference() is None  # off -> pure ideal-gas root-find
    qed = em_particle(num_quad=64, qed_order=qed_order).qed_eos_reference()
    T_qed = em_temperature_entropy(4.0, **kw, qed=qed)
    got = -12.0 * (T_qed - T_EM_ASYMPTOTE) / T_EM_ASYMPTOTE
    assert got == pytest.approx(dneff, rel=1e-3)


def test_entropy_reference_carries_a_kept_qed_constant():
    """Kept c_4, c_5 stay in the photon gas and shift the late T_EM by (1+delta)^(-1/3)."""
    kw = dict(logx0=-8.0, me=ME, mass0=ME, dofs_g=2, T0=1.0, electron=_ref_electron())
    kept = em_particle(num_quad=64, qed_order=5).qed_eos_reference()
    delta = C4 * E_FOUR + C5 * E_FIVE

    def dropped_late(T, m):  # the same EoS with the constant gone once the e+- are
        rho, P = kept(T, m)
        if float(m / T) < 1.0:
            return rho, P
        P0 = math.pi**2 / 45 * delta * T**4
        return rho - 3 * P0, P - P0

    a_kept, a_dropped = em_asymptote(**kw, qed=kept), em_asymptote(**kw, qed=dropped_late)
    assert a_kept / a_dropped == pytest.approx((1 + delta) ** (-1 / 3), rel=1e-9)
    assert em_temperature_entropy(4.0, **kw, qed=kept) == pytest.approx(a_kept, rel=1e-10)


def test_entropy_reference_tracks_the_bsm_eos():
    """The reference has to carry the march's own extra species, which also moves its asymptote."""
    electron = _ref_electron()
    bsm = BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP).bsm_reference()
    a_sm = em_asymptote(electron, logx0=-4.6, me=ME, mass0=ME, dofs_g=2, T0=1.0)
    a_bsm = em_asymptote(electron, logx0=-4.6, me=ME, mass0=ME, dofs_g=2, T0=1.0, bsm=bsm)
    # the SM asymptote is (11/4)^(1/3) up to the finite-x0 electron mass, which it thereby measures
    assert a_sm == pytest.approx(T_EM_ASYMPTOTE, rel=1e-4)
    assert a_sm != T_EM_ASYMPTOTE
    # A' is still semi-relativistic at x0, so the fully relativistic (21/4)^(1/3) is an upper bound
    assert a_sm < a_bsm < (21.0 / 4.0) ** (1.0 / 3.0)
    # by logx = 4 the root-find has converged onto that asymptote from below
    T_end = em_temperature_entropy(
        4.0, logx0=-4.6, me=ME, mass0=ME, dofs_g=2, T0=1.0, electron=electron, bsm=bsm
    )
    assert T_end < a_bsm
    assert T_end == pytest.approx(a_bsm, rel=1e-10)


def test_entropy_reference_with_light_bsm_dofs():
    """Bosonic dofs that never decouple push T_EM far above the SM window, to (21/4)^(1/3)."""
    light = [{"dofs": 2, "mass": 1e-3}, {"dofs": 3, "mass": 2e-3}]
    bsm = BSMEMParticle(**_em_kwargs(), bsm_species=light).bsm_reference()
    T_end = em_temperature_entropy(
        20.0, logx0=-4.6, me=ME, mass0=ME, dofs_g=2, T0=1.0, electron=_ref_electron(), bsm=bsm
    )
    assert T_end == pytest.approx((21.0 / 4.0) ** (1.0 / 3.0), rel=2e-4)
