"""The ALP on 2602's fixed SM bath (experiments/neff_alp): the lepton cross sections against 2410
App. B, the Primakoff weight against 2602 (2.16), the coupling axis and the per-row seed, the plasma
mass (2.17) and the (2.20) readout."""

import math

import pytest
import torch
from scipy.integrate import quad

from beans.condition import ConditionPrior, LogAxis
from beans.kinematics import minkowski_inner
from beans.particle import EquilibriumParticle
from experiments.freeze_in import FreezeInIC
from experiments.gstar import DOF, SMClock
from experiments.neff_alp.bath import (
    ALPHA,
    LEPTONS,
    T_F,
    LeptonAnnihilation,
    LeptonCompton,
    PhotonMass,
    Primakoff,
)
from experiments.neff_alp.experiment import NeffAlpExperiment, delta_neff
from tests.experiments.conftest import prepare

X0 = 3.0  # clock origin m/T = 3: at logx0 the comoving T is 1 and the lepton mass 3
N_SERIES = 400  # Bose series of the equilibrium ALP and photon, exact to e^-24 above y 0.06


def _unscaled(condition):
    return torch.tensor(1.0)


def _parts(m_gev, clock, n_c=1):
    """[alp, photon, fermion] on the clock (fermion vacuum mass m_gev, the clock mass clock.m)."""
    alp = EquilibriumParticle(
        mass=0.0, is_boson=True, temperature=1.0, dofs=1, mass0=1.0, n_dist=N_SERIES
    )
    kw = dict(mass0=clock.m, temperature=1.0, num_quad=64)
    photon = EquilibriumParticle(mass=0.0, is_boson=True, dofs=2, n_dist=N_SERIES, **kw)
    fermion = EquilibriumParticle(
        mass=m_gev, is_boson=False, dofs=4 * n_c, quadrature="hermgauss", **kw
    )
    photon.clock = fermion.clock = clock
    return torch.nn.ModuleList([alp, photon, fermion])


def _cm_legs(s, m2_2, m2_3, m2_4, cos):
    """beans' legs (p1 massless along +z, p2 along -z; p3 at polar angle acos(cos), p4 opposite) in
    the CM frame at s, as a (1, 4, 4) tensor."""
    rs = math.sqrt(s)
    k_i = (s - m2_2) / (2 * rs)
    k_f = math.sqrt((s - m2_3 - m2_4) ** 2 - 4 * m2_3 * m2_4) / (2 * rs)
    sin = math.sqrt(max(1.0 - cos**2, 0.0))

    def leg(m2, k, nx, nz):
        return [math.sqrt(k**2 + m2), k * nx, 0.0, k * nz]

    legs = [leg(0.0, k_i, 0, 1), leg(m2_2, k_i, 0, -1), leg(m2_3, k_f, sin, cos)]
    return torch.tensor([[*legs, leg(m2_4, k_f, -sin, -cos)]])


@pytest.mark.parametrize(
    "cls, x",
    [(LeptonAnnihilation, x) for x in (0.2, 0.02, 1e-3)]
    + [(LeptonCompton, x) for x in (0.9, 0.2, 1e-3)],
)
def test_cross_section_matches_2410_appendix_b(cls, x):
    """sigma(s) from the spin-summed weight against 2410.21253 App. B at x = m^2/s, independent of
    2602's normalisation; its lepton Compton numerator reads 4x - 2x - x^2 - 3 (< 0), a typo for the
    quark line's 4x - 2 ln x - x^2 - 3."""
    m = LEPTONS["mu"]
    m2, c = X0**2, 1.0  # the weight is c x a function of the invariants: any units
    ann = cls is LeptonAnnihilation
    legs = ((0, 1), (2, 2)) if ann else ((0, 2), (1, 2))
    term = cls(*legs, _parts(m, SMClock(X0, m)), c, _unscaled)
    s = m2 / x
    if ann:  # l+ l- -> gamma a on beans' a gamma -> l l legs (same s, t); 1/(g_l g_l)
        m2_legs, avg, flux = (0.0, m2, m2), 1 / 4, math.sqrt(1 - 4 * x)
        ref = x * math.atanh(math.sqrt(1 - 4 * x)) / (4 * math.pi * (1 - 4 * x))
    else:  # l gamma -> l a on a l -> gamma l; the weight counts both targets, 1/(2 g_l g_gamma)
        m2_legs, avg, flux = (m2, 0.0, m2), 1 / 8, 1.0
        ref = x * (4 * x - 2 * math.log(x) - x**2 - 3) / (32 * math.pi * (1 - x))

    def integrand(cos):
        return float(term.get_amplitude(_cm_legs(s, *m2_legs, cos)))

    # sigma = k_f / (32 pi s k_i) int dcos W, the collinear peaks have width ~x
    peaks = [-1 + x, 1 - x]
    integral = quad(integrand, -1.0, 1.0, points=peaks, epsabs=0.0, epsrel=1e-11, limit=400)[0]
    sigma = avg * integral / (32 * math.pi * s * flux)
    # sigma f_a^2/e^2, c = e^2 m^2/(2 f_a^2)
    assert sigma * m2 / (2 * c) == pytest.approx(ref, rel=1e-8)


def _primakoff_2602(s, t, m2, ma2, mg2, q2, n_c):
    """2602 (2.16) without g^2: the averaged |M|^2 at m_a^2 = ma2."""
    br = (
        -2 * m2 * ma2**2
        - t * (ma2**2 + 2 * (s - m2) ** 2 - 2 * ma2 * (s + m2) ** 2)
        - 2 * t**2 * (s - ma2)
        - t**3
    )
    return math.pi * ALPHA * q2 / (2 * n_c * (t - mg2) ** 2) * br


@pytest.mark.parametrize("n_c, q2, quark", [(1, 1.0, False), (3, 4 / 9, True)])
@pytest.mark.parametrize("T", [3.0, 0.5])
def test_primakoff_weight_is_the_spin_summed_2602(n_c, q2, quark, T):
    """W = 16 N_c^2 |M|^2 of (2.16) at m_a -> 0 (g_gamma 2 x (2 N_c) in x (2 N_c) out x 2 charges),
    in the clock's units (1 GeV = 1/T at the start); quark targets vanish below 1 GeV."""
    m, g = 2.0, 1e-6
    clock = SMClock(m / T, m)
    parts = _parts(m, clock, n_c)
    term = Primakoff(
        (0, 2), (1, 2), parts, g_gev=g, m_gev=m, q2=q2, n_c=n_c, quark=quark, clock=clock,
        photon_mass=lambda T_: 0.3 * T_,
        row_factor=_unscaled,
    )  # fmt: skip
    prepare(parts, math.log(m / T))
    torch.manual_seed(0)
    with torch.no_grad():
        p, det = term.sample_phase_space(64, y1=torch.full((1, 1), 2.0))
        amp = term.get_amplitude(p)
    if quark and T < 1.0:
        assert amp == 0.0
        return
    p1, p2, p3, _ = p.unbind(dim=-2)
    s = minkowski_inner(p1 + p2, p1 + p2)
    t = minkowski_inner(p1 - p3, p1 - p3)
    ref = 16 * n_c**2 * (g * T) ** 2 * _primakoff_2602(s, t, (m / T) ** 2, 0.0, 0.3**2, q2, n_c)
    keep = det > 0
    torch.testing.assert_close(
        amp.expand_as(det)[keep], ref.expand_as(det)[keep], rtol=1e-10, atol=0.0
    )


@pytest.mark.parametrize("kind", ["annihilation", "compton", "primakoff"])
def test_coupling_axis_scales_each_row_by_its_coupling(kind):
    """With a 'coupling' log axis (half-width 1 decade) and the experiment's row factor, the weight
    of row c is the centre's times 10^(power c): f_a^-2 for the leptons, g^2 for Primakoff; the same
    draws, two rows."""
    m = LEPTONS["mu"]
    clock = SMClock(X0, m)
    parts = _parts(m, clock)
    exp = NeffAlpExperiment.__new__(NeffAlpExperiment)
    exp.condition_prior = ConditionPrior(coupling=LogAxis(1.0))
    exp.power = power = 2 if kind == "primakoff" else -2
    if kind == "primakoff":
        kw = dict(
            g_gev=1e-6, m_gev=m, q2=1.0, n_c=1, quark=False, clock=clock,
            photon_mass=lambda T_: 0.3 * T_,
        )  # fmt: skip
        terms = [
            Primakoff((0, 2), (1, 2), parts, **kw, row_factor=r)
            for r in (_unscaled, exp._row_factor)
        ]
    else:
        cls, legs = (
            (LeptonAnnihilation, ((0, 1), (2, 2)))
            if kind == "annihilation"
            else (LeptonCompton, ((0, 2), (1, 2)))
        )
        terms = [cls(*legs, parts, 1e-12, r) for r in (_unscaled, exp._row_factor)]
    rows = torch.tensor([[0.0], [0.5]])
    prepare(parts, math.log(X0), rows)
    torch.manual_seed(0)
    with torch.no_grad():
        p, det = terms[0].sample_phase_space(64, y1=torch.full((2, 1), 30.0))
        ratio = terms[1].get_amplitude(p) / terms[0].get_amplitude(p)
    keep = det > 0
    assert keep[0].any() and keep[1].any()
    ref = torch.tensor([1.0, 10.0 ** (0.5 * power)]).reshape(2, *[1] * (ratio.ndim - 1))
    torch.testing.assert_close(
        ratio.expand_as(det)[keep], ref.expand_as(det)[keep], rtol=1e-14, atol=0.0
    )


def test_seed_per_row_is_the_rows_freeze_in():
    """_boundary_seed scales kappa by each row's rate factor: n/n_eq ∝ the rate while dilute, -> 1
    when kappa >> 1."""
    y = torch.logspace(-2.5, 2.0, 19)
    ic = FreezeInIC(y, torch.full_like(y, 1e-6), lambda y_: 1 / torch.expm1(y_))
    exp = NeffAlpExperiment.__new__(NeffAlpExperiment)
    exp.seed, exp.seed_scale, exp.power = ic, 1.0, -2
    exp.condition_prior = ConditionPrior(coupling=LogAxis(4.0))
    # f_a x1, x10 (rate 1e-2), x1e-4 (rate 1e8: kappa 100)
    rows = torch.tensor([[0.0], [0.25], [-1.0]])
    occ, log_n = exp._boundary_seed(None, rows)
    n = log_n.exp()
    assert abs(float(n[0]) - 1e-6) < 1e-12 and abs(float(n[1] / n[0]) - 1e-2) < 1e-6
    assert abs(float(n[2]) - 1.0) < 1e-12
    torch.testing.assert_close(
        occ(torch.full((3,), 1.0)), -torch.expm1(-1e-6 * torch.tensor([1.0, 1e-2, 1e8]))
    )


def test_photon_mass_relativistic_ee_and_continuity():
    """m_gamma -> e T/3 for m_e << T << m_mu (2602 Fig. 5: e^2 n^2/rho of a massless e+- gas is
    0.1158 e^2 T^2), continuous through the 0.1-1 GeV interpolation."""
    mg = PhotonMass()
    e = math.sqrt(4 * math.pi * ALPHA)
    zeta3 = 1.2020569031595942
    n, rho = 3 * zeta3 / (4 * math.pi**2) * 4, 7 / 8 * math.pi**2 / 30 * 4
    assert abs(mg(0.01) / (e * 0.01) - math.sqrt(n * n / rho)) < 2e-3
    for T in (0.1, 1.0):
        assert abs(mg(T * (1 + 1e-6)) / mg(T * (1 - 1e-6)) - 1) < 1e-4
    assert mg(10.0) > mg(1.0 * (1 + 1e-6)) > mg(0.1)


def test_neff_readout_of_a_thermal_alp_decoupled_at_10_75():
    """(2.20) on a BE ALP decoupled at h_eff = 10.75 and read at 5 MeV:
    (4/7)(11/4)^(4/3)(h_f/10.75)^(4/3) = 0.576 (2602 Fig. 6 mu plateau), whatever the comoving
    normalisation tau."""
    h_d = float(DOF.h_eff(5e-3))
    want = 4 / 7 * (11 / 4) ** (4 / 3) * (float(DOF.h_eff(T_F)) / h_d) ** (4 / 3)
    for tau in (1.0, 2.7):
        got = delta_neff(math.pi**2 / 30 * tau**4, tau, 5e-3)
        assert abs(got / want - 1) < 1e-12
    assert 0.55 < want < 0.60 and abs(h_d / 10.75 - 1) < 0.02
