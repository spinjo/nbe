"""Fixed-background N_eff, step 1 (Run A) validation ladder V1/V2: the exact entropy reference and the
per-step EM energy-balance solve (coupling off). Fast, CPU-only, no march machinery. V3-V5 (full-range
drivers, neutrino coupling) are manual, not here."""

import math

import pytest
import torch

from beans.ode.schemes import BDF2, CrankNicolson, EMBalance, ExplicitEuler, ImplicitEuler
from beans.particle import EquilibriumParticle
from experiments.neff.analytic import (
    T_EM_ASYMPTOTE,
    em_temperature_entropy,
    make_electron,
)
from experiments.neff.bath import (
    NeffNoMixing,
    NeutrinoElectronAnnihilation,
    NeutrinoElectronScattering,
    NeutrinoSelfInteraction,
)

ME = 0.5110
MASS0 = 0.5110
DOFS_E = 4


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


# --- V1: exact entropy reference + moment cross-checks ------------------------------------------
def test_entropy_reference_asymptote():
    # deep-relativistic start (x0=1e-8) and late end (x=1e4): electrons fully annihilated -> the EM
    # entropy is carried by the photon alone, T_EM/T0 -> (11/4)^(1/3) exactly.
    el = make_electron(ME, MASS0, DOFS_E, num_laggauss=64)
    T = em_temperature_entropy(
        4.0, logx0=-8.0, me=ME, mass0=MASS0, dofs_e=DOFS_E, num_laggauss=64, electron=el
    )
    assert abs(T - T_EM_ASYMPTOTE) < 1e-7


def test_entropy_reference_x0_limit():
    # at x == x0 the conserved entropy is met at T0 exactly (no rise yet)
    el = make_electron(ME, MASS0, DOFS_E, num_laggauss=64)
    T = em_temperature_entropy(
        -2.0, logx0=-2.0, me=ME, mass0=MASS0, dofs_e=DOFS_E, num_laggauss=64, electron=el
    )
    assert T == pytest.approx(1.0, abs=1e-12)


def test_entropy_reference_monotone():
    el = make_electron(ME, MASS0, DOFS_E, num_laggauss=64)
    prev = 0.0
    for logx in [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]:
        T = em_temperature_entropy(
            logx, logx0=-2.0, me=ME, mass0=MASS0, dofs_e=DOFS_E, num_laggauss=64, electron=el
        )
        assert T >= prev - 1e-12
        prev = T


def test_electron_moments_reference():
    # fermion dofs=4, m=1, T=1, mu=0 vs an independent scipy.quad reference (see driver notes)
    el = make_electron(1.0, 1.0, DOFS_E, num_laggauss=128)
    T = torch.tensor([[1.0]])
    m = torch.tensor([[1.0]])
    zero = torch.zeros_like(T)
    eta, n, rho, P, _ = el._get_equi_moments(temperature=T, chemical_potential=zero, mass=m)
    assert float(n) == pytest.approx(0.3069937319, rel=1e-4)
    assert float(rho) == pytest.approx(1.0628256989, rel=1e-4)
    assert float(P) == pytest.approx(0.3176054867, rel=1e-4)
    assert float(eta) == pytest.approx(0.0550046194, rel=1e-4)
    # exact thermodynamic identity rho - 3P = 2 m^2 eta
    assert float(rho - 3 * P) == pytest.approx(2 * 1.0**2 * float(eta), rel=1e-10)


def test_photon_energy_massless():
    # massless boson dofs=2: energy density = pi^2/15 T^4 (the analytic form used in the EM solve)
    ph = EquilibriumParticle(
        mass=0.0, is_boson=True, temperature=1.0, dofs=2, mass0=MASS0, n_dist=100
    )
    rho0 = torch.zeros(1, 0)
    for logx, T in [(-1.0, 1.0), (2.0, 1.0)]:
        ph.set_logx(logx)
        ph.prepare(rho0)
        assert float(ph.get_energy_density()[0]) == pytest.approx(math.pi**2 / 15 * T**4, rel=1e-5)


# --- F1: comoving-coupling amplitude scaling -----------------------------------------------------
def test_amplitude_comoving_invariance():
    # |M|^2 is a physical (dimensionless) scalar, so the comoving amplitude (comoving momenta y=a*p_phys,
    # comoving couplings GF_com=GF/a^2, me_com=a*me) must be INDEPENDENT of the scale factor a for a fixed
    # physical configuration. Before F1 the constant physical GF/me fed comoving momenta gave |M|^2 a
    # spurious a^4 (GF terms) / a^2 (me term); this pins the invariance directly.
    el = EquilibriumParticle(
        mass=ME, is_boson=False, temperature=1.0, dofs=DOFS_E, mass0=MASS0, n_dist=100
    )
    nu = EquilibriumParticle(
        mass=0.0, is_boson=False, temperature=1.0, dofs=6, mass0=MASS0, n_dist=100
    )
    parts = torch.nn.ModuleList([el, nu])
    terms = [
        NeutrinoElectronScattering(particles=parts, me=ME, GF=1e-3),
        NeutrinoElectronAnnihilation(particles=parts, me=ME, GF=1e-3),
        NeutrinoSelfInteraction(particles=parts, me=ME, GF=1e-3),
    ]
    torch.manual_seed(0)
    p_phys = torch.randn(5, 4, 4)  # arbitrary physical four-momenta (amplitude is pure algebra)
    for term in terms:
        vals = []
        for a in (1.0, 7.0, 0.3):
            el.set_logx(math.log(a * MASS0))  # scale factor a = exp(logx)/mass0
            amp, _ = term.get_amplitude(a * p_phys)
            vals.append(amp)
        for v in vals[1:]:
            torch.testing.assert_close(v, vals[0], rtol=1e-9, atol=1e-12)


# --- V2: the per-step EM energy-balance solve ----------------------------------------------------
def _build_em(num_laggauss=64):
    T0 = 1.0
    el = EquilibriumParticle(
        mass=ME,
        is_boson=False,
        temperature=T0,
        dofs=DOFS_E,
        mass0=MASS0,
        learn_temperature=True,
        num_laggauss=num_laggauss,
        n_dist=100,
    )
    el.net.generator_params.requires_grad_(False)
    ph = EquilibriumParticle(
        mass=0.0,
        is_boson=True,
        temperature=T0,
        dofs=2,
        mass0=MASS0,
        learn_temperature=True,
        net=el.net,
        num_laggauss=num_laggauss,
        n_dist=100,
    )
    bath = NeffNoMixing(
        me=ME,
        GF=1.1664e-11,
        particles=torch.nn.ModuleList([el, ph]),
        mP=1.221e22,
        mass0=MASS0,
        use_gpu=False,
        processes="none",
    )
    return el, ph, bath


def _march(dlogx, logx0=-1.0, logx_max=2.5, scheme=None, num_laggauss=64):
    # drive the EM solve on a fixed grid with the scheme's em_balance coefficients + history carry
    # (em_commit), exactly as _march_em_only does; default scheme = Crank-Nicolson.
    scheme = scheme if scheme is not None else CrankNicolson()
    el, ph, bath = _build_em(num_laggauss)
    rho0 = torch.zeros(1, 0)
    lx = logx0
    el.set_logx(lx)
    el.prepare(rho0)
    ph.set_logx(lx)
    ph.prepare(rho0)
    dlogx_prev = None
    Ts = {}
    while lx < logx_max - 1e-12:
        lxn = min(lx + dlogx, logx_max)
        el.set_logx(lx)
        el.prepare(rho0)
        ph.set_logx(lx)
        ph.prepare(rho0)
        bath.em_freeze(lx, lxn)
        el.set_logx(lxn)
        ph.set_logx(lxn)
        has_prev = dlogx_prev is not None
        coeffs = scheme.em_balance(
            has_old=has_prev, has_prev=has_prev, dlogx=lxn - lx, dlogx_prev=dlogx_prev
        )
        Ts[round(lxn, 6)] = bath.em_step_update(lx, lxn, coeffs, 0.0)
        bath.em_commit()
        dlogx_prev = lxn - lx
        lx = lxn
    return Ts


def test_em_solve_cn_second_order():
    # self-convergence (isolates discretization from the moment-quadrature EoS floor): CN halving ->
    # error / ~4.
    fine = _march(0.00625)
    errs = []
    for d in (0.1, 0.05, 0.025):
        Ts = _march(d)
        errs.append(max(abs(Ts[k] - fine[k]) for k in Ts if k in fine))
    assert errs[0] / errs[1] > 3.3
    assert errs[1] / errs[2] > 3.3


def test_em_solve_bdf2_second_order():
    # C2: the BDF2 EM-balance form (default neff integrator) is 2nd-order on a fixed grid too.
    fine = _march(0.00625, scheme=BDF2())
    errs = []
    for d in (0.1, 0.05, 0.025):
        Ts = _march(d, scheme=BDF2())
        errs.append(max(abs(Ts[k] - fine[k]) for k in Ts if k in fine))
    assert errs[0] / errs[1] > 3.3
    assert errs[1] / errs[2] > 3.3


def test_em_solve_implicit_euler_first_order():
    fine = _march(0.00625, scheme=ImplicitEuler())
    errs = []
    for d in (0.1, 0.05, 0.025):
        Ts = _march(d, scheme=ImplicitEuler())
        errs.append(max(abs(Ts[k] - fine[k]) for k in Ts if k in fine))
    assert errs[0] / errs[1] > 1.7
    assert errs[1] / errs[2] > 1.7


def test_em_step_update_stashes_committed_moments():
    # the closure telemetry (Sec. 3.2) reads bath._em_last on committed steps: finite src_new /
    # rho_EM and the coupling_source echoed back (0 here -> no flux leaks into the EM sector).
    ie = EMBalance(c_n=1.0, c_nm1=0.0, w_old=0.0, w_new=1.0)
    el, ph, bath = _build_em()
    rho0 = torch.zeros(1, 0)
    el.set_logx(-1.0)
    el.prepare(rho0)
    ph.set_logx(-1.0)
    ph.prepare(rho0)
    bath.em_freeze(-1.0, -0.9)
    el.set_logx(-0.9)
    ph.set_logx(-0.9)
    bath.em_step_update(-1.0, -0.9, ie, coupling_source=0.0)
    last = bath._em_last
    assert math.isfinite(last["src_new"]) and last["src_new"] > 0.0  # 2 m_e^2 eta_e > 0
    assert math.isfinite(last["rho_EM"]) and last["rho_EM"] > 0.0
    assert last["coupling_source"] == 0.0
    # a nonzero coupling source is echoed verbatim (the experiment integrates it as Q)
    bath.em_step_update(-1.0, -0.9, ie, coupling_source=0.123)
    assert bath._em_last["coupling_source"] == 0.123


def test_explicit_euler_coupling_at_old_endpoint():
    # explicit Euler's EM balance is (w_old=1, w_new=0): it evaluates its source AND its coupling at the
    # OLD endpoint. The freshly measured flux (coupling_source) must therefore land in the w_old slot, not
    # the zero-weighted w_new slot. Regression guard for the one-step-lag bug: on the FIRST step the stored
    # previous coupling is 0, so the buggy code (fresh flux -> zeroed new slot, stale 0 in old slot) would
    # apply NO coupling and give T_new identical to the coupling-off solve.
    ee = ExplicitEuler().em_balance(has_old=False, has_prev=False, dlogx=0.1, dlogx_prev=None)
    assert ee == (1.0, 0.0, 1.0, 0.0)

    def solve(coupling):
        el, ph, bath = _build_em()
        rho0 = torch.zeros(1, 0)
        el.set_logx(-1.0)
        el.prepare(rho0)
        ph.set_logx(-1.0)
        ph.prepare(rho0)
        bath.em_freeze(-1.0, -0.9)
        el.set_logx(-0.9)
        ph.set_logx(-0.9)
        return bath.em_step_update(-1.0, -0.9, ee, coupling_source=coupling)

    # a positive coupling drains energy from the EM sector, so T_new must drop relative to coupling-off
    T_off = solve(0.0)
    T_drain = solve(0.5)  # large synthetic flux so the effect clears the bisection tolerance
    assert T_drain < T_off - 1e-6


def test_em_embedded_error_predictor():
    # The EM sector exposes a BDF2 Milne local-error predictor so the stepper can control T_EM at the
    # same level as the neutrino (stepper._fold_em_err). It is None on the implicit-Euler self-start
    # (no two-solution history) and, once history exists, equals the noise-free linear extrapolation
    # rho_n + w*(rho_n - rho_{n-1}) (w=1 on this equal grid -> 2*rho_{n-1} - rho_{n-2}).
    el, ph, bath = _build_em()
    rho0 = torch.zeros(1, 0)
    lx, dlogx = -1.0, 0.1
    el.set_logx(lx)
    el.prepare(rho0)
    ph.set_logx(lx)
    ph.prepare(rho0)
    dlogx_prev, rho_hist, preds = None, [], []
    for _ in range(4):
        lxn = lx + dlogx
        el.set_logx(lx)
        el.prepare(rho0)
        ph.set_logx(lx)
        ph.prepare(rho0)
        bath.em_freeze(lx, lxn)
        el.set_logx(lxn)
        ph.set_logx(lxn)
        has_prev = dlogx_prev is not None
        coeffs = BDF2().em_balance(
            has_old=has_prev, has_prev=has_prev, dlogx=dlogx, dlogx_prev=dlogx_prev
        )
        bath.em_step_update(lx, lxn, coeffs, 0.0)
        rho_hist.append(bath._em_last["rho_EM"])
        preds.append(bath._em_last["rho_EM_pred"])
        bath.em_commit()
        dlogx_prev, lx = dlogx, lxn
    assert preds[0] is None  # self-start (implicit Euler): no predictor
    for k in (2, 3):  # BDF2 steps: predictor = linear extrapolation of the committed rho_EM history
        assert preds[k] == pytest.approx(2.0 * rho_hist[k - 1] - rho_hist[k - 2], rel=1e-12)
        milne = abs(
            rho_hist[k] - preds[k]
        )  # nonzero (rho_EM is curving as T_EM rises) but 2nd-order small
        assert 0.0 < milne < 1e-2 * rho_hist[k]


def test_em_solve_matches_entropy_reference():
    # physics closure: the energy-balance solve tracks the entropy reference to the EoS-consistency
    # floor of the shared moment quadrature (both use the same nl, so it cancels to ~1e-4 at nl=64).
    ref = make_electron(ME, MASS0, DOFS_E, num_laggauss=64)
    Ts = _march(0.0125)
    dev = max(
        abs(
            Ts[k]
            - em_temperature_entropy(
                k, logx0=-1.0, me=ME, mass0=MASS0, dofs_e=DOFS_E, num_laggauss=64, electron=ref
            )
        )
        for k in Ts
    )
    assert dev < 5e-4
