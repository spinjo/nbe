"""Fixed-background N_eff validation ladder V1/V2: the exact entropy reference and the
per-step EM energy-balance solve (coupling off). Fast, CPU-only, no march machinery. V3-V5 (full-range
drivers, neutrino coupling) are manual, not here."""

import math

import pytest
import torch

from beans.particle import EquilibriumParticle
from beans.quadrature import get_nodes_weights
from experiments.neff.analytic import (
    T_EM_ASYMPTOTE,
    em_temperature_entropy,
    make_electron,
)
from experiments.neff.bath import (
    NeffNoMixing,
    NeutrinoCrossScattering,
    NeutrinoElectronAnnihilation,
    NeutrinoElectronScattering,
    NeutrinoFlavourAnnihilation,
    NeutrinoSelfInteraction,
)
from experiments.neff.particle import EMParticle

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
    el = make_electron(ME, MASS0, DOFS_E, num_quad=64)
    T = em_temperature_entropy(
        4.0, logx0=-8.0, me=ME, mass0=MASS0, dofs_e=DOFS_E, dofs_g=2, num_quad=64, electron=el
    )
    assert abs(T - T_EM_ASYMPTOTE) < 1e-7


def test_entropy_reference_x0_limit():
    # at x == x0 the conserved entropy is met at T0 exactly (no rise yet)
    el = make_electron(ME, MASS0, DOFS_E, num_quad=64)
    T = em_temperature_entropy(
        -2.0, logx0=-2.0, me=ME, mass0=MASS0, dofs_e=DOFS_E, dofs_g=2, num_quad=64, electron=el
    )
    assert T == pytest.approx(1.0, abs=1e-12)


def test_entropy_reference_monotone():
    el = make_electron(ME, MASS0, DOFS_E, num_quad=64)
    prev = 0.0
    for logx in [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]:
        T = em_temperature_entropy(
            logx, logx0=-2.0, me=ME, mass0=MASS0, dofs_e=DOFS_E, dofs_g=2, num_quad=64, electron=el
        )
        assert T >= prev - 1e-12
        prev = T


def test_electron_moments_reference():
    # fermion dofs=4, m=1, T=1, mu=0 vs an independent scipy.quad reference (see driver notes)
    el = make_electron(1.0, 1.0, DOFS_E, num_quad=128)
    T = torch.tensor([[1.0]])
    m = torch.tensor([[1.0]])
    zero = torch.zeros_like(T)
    eta, n, rho, P = el._get_equi_moments(temperature=T, chemical_potential=zero, mass=m)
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
    condition0 = torch.zeros(1, 0)
    for logx, T in [(-1.0, 1.0), (2.0, 1.0)]:
        ph.set_logx(logx)
        ph.prepare(condition0)
        assert float(ph.get_energy_density()[0]) == pytest.approx(math.pi**2 / 15 * T**4, rel=1e-5)


# --- comoving-coupling amplitude scaling -----------------------------------------------------
def test_amplitude_comoving_invariance():
    # |M|^2 is a physical (dimensionless) scalar, so the comoving amplitude (comoving momenta y=a*p_phys,
    # comoving couplings GF_com=GF/a^2, me_com=a*me) must be INDEPENDENT of the scale factor a for a fixed
    # physical configuration.
    el = EquilibriumParticle(
        mass=ME, is_boson=False, temperature=1.0, dofs=DOFS_E, mass0=MASS0, n_dist=100
    )
    nu = EquilibriumParticle(
        mass=0.0, is_boson=False, temperature=1.0, dofs=6, mass0=MASS0, n_dist=100
    )
    parts = torch.nn.ModuleList([el, nu])
    terms = [
        NeutrinoElectronScattering(
            idxs_in=(1, 0),
            idxs_out=(1, 0),
            particles=parts,
            me=ME,
            GF=1e-3,
            C_alpha=1.1449,
            delta=1.0,
        ),
        NeutrinoElectronAnnihilation(
            idxs_in=(1, 1), idxs_out=(0, 0), particles=parts, me=ME, GF=1e-3, delta=1.0
        ),
        NeutrinoSelfInteraction(
            idxs_in=(1, 1), idxs_out=(1, 1), particles=parts, me=ME, GF=1e-3, n_flavours=1
        ),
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


def test_annihilation_cc_split_by_flavour():
    # e+e- <-> nu nubar (B.8) must carry the same CC enhancement as scattering (B.9): nu_e (delta=1)
    # annihilates strictly harder than nu_x (delta=0) over on-shell phase space.
    parts = torch.nn.ModuleList(
        [
            EquilibriumParticle(
                mass=ME, is_boson=False, temperature=1.0, dofs=DOFS_E, mass0=MASS0, n_dist=100
            ),
            EquilibriumParticle(
                mass=0.0, is_boson=False, temperature=1.0, dofs=6, mass0=MASS0, n_dist=100
            ),
        ]
    )
    parts[0].set_logx(math.log(MASS0))  # scale factor a = 1
    kw = dict(idxs_in=(1, 1), idxs_out=(0, 0), particles=parts, me=ME, GF=1e-3)
    ann_e = NeutrinoElectronAnnihilation(delta=1.0, **kw)
    ann_x = NeutrinoElectronAnnihilation(delta=0.0, **kw)
    # on-shell nu(0) nu(0) -> e(me) e(me) CM momenta at sqrt(s)=2E, scattering angle theta
    E = 3.0 * ME
    pe = math.sqrt(E**2 - ME**2)
    ct = torch.linspace(-0.9, 0.9, 16)
    st = torch.sqrt(1.0 - ct**2)
    z, o = torch.zeros_like(ct), torch.ones_like(ct)
    p1 = torch.stack([E * o, z, z, E * o], -1)
    p2 = torch.stack([E * o, z, z, -E * o], -1)
    p3 = torch.stack([E * o, pe * st, z, pe * ct], -1)
    p4 = torch.stack([E * o, -pe * st, z, -pe * ct], -1)
    p = torch.stack([p1, p2, p3, p4], dim=-2)
    amp_e, _ = ann_e.get_amplitude(p)
    amp_x, _ = ann_x.get_amplitude(p)
    assert (amp_x >= -1e-9).all() and (amp_e >= -1e-9).all()
    assert (amp_e > amp_x).all()  # CC enhancement strictly positive on-shell


def _boosted_massless_2to2(E, thetas, beta_x):
    # CM massless nu nu -> nu nu at scattering angle theta, then a common x-boost so the four leg
    # energies differ while total 4-momentum (hence E1+E2 = E3+E4) is still conserved.
    ct, st = torch.cos(thetas), torch.sin(thetas)
    z, o = torch.zeros_like(ct), torch.ones_like(ct)
    p1 = torch.stack([E * o, z, z, E * o], -1)
    p2 = torch.stack([E * o, z, z, -E * o], -1)
    p3 = torch.stack([E * o, E * st, z, E * ct], -1)
    p4 = torch.stack([E * o, -E * st, z, -E * ct], -1)
    p = torch.stack([p1, p2, p3, p4], dim=-2)
    g = 1.0 / math.sqrt(1.0 - beta_x**2)
    en, px = p[..., 0].clone(), p[..., 1].clone()
    p[..., 0] = g * (en - beta_x * px)
    p[..., 1] = g * (px - beta_x * en)
    return p


def test_cross_scattering_amplitude_and_flavour_weight():
    # cross-flavour nu_e nu_x -> nu_e nu_x (B.10+B.11): |M|^2 >= 0 and strictly linear in flavour_weight.
    parts = torch.nn.ModuleList(
        [
            EquilibriumParticle(
                mass=0.0, is_boson=False, temperature=1.0, dofs=2, mass0=MASS0, n_dist=100
            ),
            EquilibriumParticle(
                mass=0.0, is_boson=False, temperature=1.0, dofs=4, mass0=MASS0, n_dist=100
            ),
        ]
    )
    parts[0].set_logx(math.log(MASS0))  # a = 1
    kw = dict(idxs_in=(0, 1), idxs_out=(0, 1), particles=parts, me=ME, GF=1e-3)
    cross1 = NeutrinoCrossScattering(flavour_weight=1.0, **kw)
    cross2 = NeutrinoCrossScattering(flavour_weight=2.0, **kw)
    p = _boosted_massless_2to2(2.0, torch.linspace(0.3, 2.8, 16), beta_x=0.4)
    a1, _ = cross1.get_amplitude(p)
    a2, _ = cross2.get_amplitude(p)
    assert (a1 >= -1e-9).all()
    torch.testing.assert_close(a2, 2.0 * a1, rtol=1e-10, atol=1e-12)


def test_escat_amplitude_sums_electron_and_positron_targets():
    # the electron species bundles e^- and e^+ into one f, so the fed scattering weight must be
    # A(e^-) + A(e^+) with the L<->R swap on positrons -- NOT 2 A(e^-) (equal only for gL = gR).
    parts = torch.nn.ModuleList(
        [
            EquilibriumParticle(
                mass=ME, is_boson=False, temperature=1.0, dofs=DOFS_E, mass0=MASS0, n_dist=100
            ),
            EquilibriumParticle(
                mass=0.0, is_boson=False, temperature=1.0, dofs=2, mass0=MASS0, n_dist=100
            ),
        ]
    )
    parts[0].set_logx(math.log(MASS0))  # a = 1: comoving couplings = physical
    sin2w = 0.231
    gV, gA = -0.5 + 2.0 * sin2w, -0.5
    ge1, ge2, gt1 = gV + gA, gV**2 + gA**2, gV - gA
    gf2, me2 = (1e-3) ** 2, ME**2
    torch.manual_seed(1)
    p = torch.randn(64, 4, 4)
    p1, p2, p3, _ = p.unbind(dim=-2)
    s = me2 + 2.0 * (p1[..., 0] * p2[..., 0] - (p1[..., 1:] * p2[..., 1:]).sum(-1))
    t = -2.0 * (p1[..., 0] * p3[..., 0] - (p1[..., 1:] * p3[..., 1:]).sum(-1))
    u = 2.0 * me2 - s - t

    def single_target(gL, gR):  # textbook nu e^- amplitude; e^+ swaps gL <-> gR
        return (
            8.0 * gf2 * (gL**2 * (s - me2) ** 2 + gR**2 * (u - me2) ** 2 + 2.0 * gL * gR * me2 * t)
        )

    for delta in (1.0, 0.0):
        C = ge2 + 2.0 * delta * (1.0 + ge1)
        gL, gR = ge1 + 2.0 * delta, gt1
        term = NeutrinoElectronScattering(
            idxs_in=(1, 0),
            idxs_out=(1, 0),
            particles=parts,
            me=ME,
            GF=1e-3,
            sin2w=sin2w,
            C_alpha=C,
            delta=delta,
        )
        amp, _ = term.get_amplitude(p)
        ref = single_target(gL, gR) + single_target(gR, gL)
        torch.testing.assert_close(amp, ref, rtol=1e-10, atol=1e-12)
        # 2 A(e^-) must NOT reproduce the target sum (gL != gR)
        assert not torch.allclose(amp, 2.0 * single_target(gL, gR), rtol=1e-3)


def test_nunu_weight_table():
    # every nu-nu sector channel is 8 G_F^2 (a_s s^2 + a_u u^2); check the mode-summed weight table
    # (units 8 G_F^2, per observed leg) and that the u^2 term uses the (p1 p4)(p2 p3) pairing.
    parts = torch.nn.ModuleList(
        [
            EquilibriumParticle(
                mass=0.0, is_boson=False, temperature=1.0, dofs=2, mass0=MASS0, n_dist=100
            ),
            EquilibriumParticle(
                mass=0.0, is_boson=False, temperature=1.0, dofs=4, mass0=MASS0, n_dist=100
            ),
        ]
    )
    parts[0].set_logx(math.log(MASS0))  # a = 1
    kw = dict(particles=parts, me=ME, GF=1e-3)
    gf2 = (1e-3) ** 2
    terms = [
        (NeutrinoSelfInteraction(idxs_in=(0, 0), idxs_out=(0, 0), n_flavours=1, **kw), 2.0, 4.0),
        (NeutrinoSelfInteraction(idxs_in=(1, 1), idxs_out=(1, 1), n_flavours=2, **kw), 3.0, 6.0),
        (
            NeutrinoCrossScattering(idxs_in=(0, 1), idxs_out=(0, 1), flavour_weight=2.0, **kw),
            2.0,
            2.0,
        ),
        (
            NeutrinoCrossScattering(idxs_in=(1, 0), idxs_out=(1, 0), flavour_weight=1.0, **kw),
            1.0,
            1.0,
        ),
        (
            NeutrinoFlavourAnnihilation(idxs_in=(0, 0), idxs_out=(1, 1), flavour_weight=2.0, **kw),
            0.0,
            2.0,
        ),
        (
            NeutrinoFlavourAnnihilation(idxs_in=(1, 1), idxs_out=(0, 0), flavour_weight=1.0, **kw),
            0.0,
            1.0,
        ),
    ]
    p = _boosted_massless_2to2(1.7, torch.linspace(0.3, 2.8, 16), beta_x=0.4)
    p1, p2, p3, p4 = p.unbind(dim=-2)

    def dot(a, b):
        return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)

    s2 = (2.0 * dot(p1, p2)) ** 2
    u2 = 4.0 * dot(p1, p4) * dot(p2, p3)  # u^2 = 4 (p1 p4)(p2 p3), massless conserving kinematics
    for term, a_s, a_u in terms:
        assert (term.a_s, term.a_u) == (a_s, a_u)
        amp, _ = term.get_amplitude(p)
        torch.testing.assert_close(amp, 8.0 * gf2 * (a_s * s2 + a_u * u2), rtol=1e-9, atol=1e-12)


def test_fcann_detailed_balance_pointwise():
    # flavour-changing annihilation across the species split: at a COMMON temperature massless FD is
    # the same f for both species, so Lambda vanishes pointwise on energy-conserving kinematics.
    parts = torch.nn.ModuleList(
        [
            EquilibriumParticle(
                mass=0.0, is_boson=False, temperature=1.0, dofs=2, mass0=MASS0, n_dist=100
            ),
            EquilibriumParticle(
                mass=0.0, is_boson=False, temperature=1.0, dofs=4, mass0=MASS0, n_dist=100
            ),
        ]
    )
    for pp in parts:
        pp.set_logx(math.log(MASS0))
        pp.prepare(torch.zeros(1, 0))
    fcann = NeutrinoFlavourAnnihilation(
        idxs_in=(0, 0), idxs_out=(1, 1), particles=parts, me=ME, GF=1e-3, flavour_weight=2.0
    )
    p = _boosted_massless_2to2(1.3, torch.linspace(0.3, 2.8, 24), beta_x=0.5)
    Lambda, pls, mns, _kappa = fcann.get_Lambda(p)
    assert torch.allclose(Lambda, torch.zeros_like(Lambda), atol=1e-12)
    assert (pls > 0).all() and (mns > 0).all()


def test_cross_scattering_detailed_balance_pointwise():
    # At a COMMON temperature and an energy-conserving config, Fermi-Dirac gives f1 f2 (1-f3)(1-f4) =
    # f3 f4 (1-f1)(1-f2) exactly (E1+E2 = E3+E4), so the per-point net Lambda must vanish -- the
    # detailed-balance guard on the mirrored cross term's gain/loss bookkeeping (no MC).
    parts = torch.nn.ModuleList(
        [
            EquilibriumParticle(
                mass=0.0, is_boson=False, temperature=1.0, dofs=2, mass0=MASS0, n_dist=100
            ),
            EquilibriumParticle(
                mass=0.0, is_boson=False, temperature=1.0, dofs=4, mass0=MASS0, n_dist=100
            ),
        ]
    )
    for pp in parts:
        pp.set_logx(math.log(MASS0))
        pp.prepare(torch.zeros(1, 0))
    cross = NeutrinoCrossScattering(
        idxs_in=(0, 1), idxs_out=(0, 1), particles=parts, me=ME, GF=1e-3, flavour_weight=2.0
    )
    p = _boosted_massless_2to2(1.3, torch.linspace(0.3, 2.8, 24), beta_x=0.5)
    Lambda, pls, mns, _kappa = cross.get_Lambda(p)
    assert torch.allclose(Lambda, torch.zeros_like(Lambda), atol=1e-12)
    assert (pls > 0).all() and (mns > 0).all()  # nonzero gain and loss (nontrivial balance)


# --- V2: the EM sector marched as one more species (EMParticle + energy-balance source) ----------
GF = 1.1664e-11
MP = 1.221e22


def _make_em_particle(num_quad=64, qed_order=0):
    em = EMParticle(
        mass=ME,
        is_boson=False,
        temperature=1.0,
        dofs=DOFS_E,
        mass0=MASS0,
        num_quad=num_quad,
        n_dist=100,
        photon_dofs=2,
        qed_order=qed_order,
    )
    return em


def _build_em_bath(num_quad=64, em_coupling=False):
    # EM species (electron) + photon bath particle (Hubble), no collisions (source-only machinery).
    em = _make_em_particle(num_quad)
    ph = EquilibriumParticle(
        mass=0.0,
        is_boson=True,
        temperature=1.0,
        dofs=2,
        mass0=MASS0,
        learn_temperature=True,
        net=em.net,
        num_quad=num_quad,
        n_dist=100,
    )
    bath = NeffNoMixing(
        me=ME,
        GF=GF,
        particles=torch.nn.ModuleList([em, ph]),
        mP=MP,
        mass0=MASS0,
        processes="none",
        em_coupling=em_coupling,
        em_marched=True,
    )
    return em, ph, bath


def _prepare(parts, logx):
    condition0 = torch.zeros(1, 0)
    for p in parts:
        p.set_logx(logx)
        p.prepare(condition0)


def test_em_quadrature_buffers_are_non_persistent_and_unshared():
    # run constants, so they stay out of state_dict(); persistent buffers are restored with an IN-PLACE
    # buf.copy_(), which on a shared quadrature-cache tensor would rewrite the rule for every later
    # caller in the process (ParameterTrajectory.restore_nearest runs on every march rollback).
    em = _make_em_particle(num_quad=16)
    assert not {"_em_nodes", "_em_weights"} & set(em.state_dict())
    em._em_nodes.zero_()  # what load_state_dict would do to a persistent buffer
    nodes, weights = get_nodes_weights(16, use_hermgauss=em._use_hermgauss)
    assert (nodes > 0).all() and (weights > 0).all()


# --- the differentiable fit surface g := rho_EM(T) -----------------------------------------------
def test_emparticle_fit_quantity_matches_reference():
    # the natgrad FIT quantity is rho_EM = rho_e(T) + rho_gamma(T); at T0=1 it must equal the library
    # electron moment (independent _get_equi_moments path) plus the analytic photon pi^2/15 T^4.
    nl = 128
    em = _make_em_particle(nl)
    logx = -0.3
    _prepare([em], logx)
    m = math.exp(logx) / MASS0 * ME  # comoving electron mass at this logx
    ref_el = make_electron(ME, MASS0, DOFS_E, num_quad=nl)
    Tt = torch.tensor([[1.0]])
    mt = torch.tensor([[m]])
    _, _, rho_e, _ = ref_el._get_equi_moments(
        temperature=Tt, chemical_potential=torch.zeros_like(Tt), mass=mt
    )
    ref = float(rho_e) + math.pi**2 / 15.0  # photon pi^2/15 * T0^4, T0=1
    y, _ = em.sample(1)
    got = float(em.fit_quantity(em.condition, y).reshape(-1)[0])
    assert got == pytest.approx(ref, rel=1e-4)


# --- finite-T QED EoS corrections (experiments/neff/qed.py) --------------------------------------
def _em_fit_value(em):
    y, _ = em.sample(1)
    return float(em.fit_quantity(em.condition, y).reshape(-1)[0])


def test_qed_order_zero_leaves_the_em_sector_untouched():
    # the default must be bit-for-bit the pre-QED code: every archived neff benchmark is no-QED.
    logx = -0.3
    base, off = _make_em_particle(64), _make_em_particle(64, qed_order=0)
    _prepare([base, off], logx)
    assert _em_fit_value(off) == _em_fit_value(base)
    assert float(off.get_energy_density()) == float(base.get_energy_density())
    assert float(off.get_pressure_density()) == float(base.get_pressure_density())


@pytest.mark.parametrize("qed_order", [2, 3])
def test_qed_fit_quantity_and_moments_agree(qed_order):
    # the fit quantity (_rho_em, vmap path) and the moment accessors (prepare -> _get_equi_moments)
    # are independent code paths; the correction must land in BOTH, exactly once each. At T0=1,
    # rho_EM = rho_e(+QED) + pi^2/15.
    em = _make_em_particle(64, qed_order=qed_order)
    _prepare([em], -0.3)
    ref = float(em.get_energy_density()) + math.pi**2 / 15.0
    assert _em_fit_value(em) == pytest.approx(ref, rel=1e-6)


@pytest.mark.parametrize("qed_order", [0, 3])
def test_qed_preserves_moment_shapes(qed_order):
    # the stored moments are per-condition (B,); an (B,1) correction would silently broadcast them to
    # (B,B) and blow up get_hubble's rho_total (caught the hard way on a Run C march).
    em = _make_em_particle(32, qed_order=qed_order)
    for batch in (1, 8):
        em.set_logx(-0.3)
        em.prepare(torch.zeros(batch, 0))
        assert em.get_energy_density().shape == (batch,)
        assert em.get_pressure_density().shape == (batch,)


@pytest.mark.parametrize("qed_order, dneff", [(2, 1.057e-2), (3, 9.626e-3)])
def test_entropy_reference_tracks_the_qed_eos(qed_order, dneff):
    # the corrections are part of the equilibrium plasma's entropy, so the reference must carry them
    # too -- otherwise a qed_order>0 march "deviates" from T_ref by the whole QED signal and the
    # solver meters (max|T_EM - T_ref|) read the physics instead of the discretization error.
    # Independent of the march: entropy bisection vs the natgrad energy solve, agreeing on dN_eff.
    el = make_electron(ME, MASS0, DOFS_E, num_quad=64)
    kw = dict(logx0=-8.0, me=ME, mass0=MASS0, dofs_e=DOFS_E, dofs_g=2, num_quad=64, electron=el)
    assert _make_em_particle(64).qed_eos_reference() is None  # off -> pure ideal-gas root-find
    qed = _make_em_particle(64, qed_order=qed_order).qed_eos_reference()
    T_qed = em_temperature_entropy(4.0, **kw, qed=qed)
    got = -12.0 * (T_qed - T_EM_ASYMPTOTE) / T_EM_ASYMPTOTE
    assert got == pytest.approx(dneff, rel=1e-3)


@pytest.mark.parametrize("qed_order", [2, 3])
def test_qed_lowers_the_em_energy_and_pressure(qed_order):
    # the O(e^2) correction is negative (it is what shifts N_eff up by ~0.01) and is a per-mille
    # effect on the EM sector at x ~ 1.
    logx = -0.3
    off, on = _make_em_particle(64), _make_em_particle(64, qed_order=qed_order)
    _prepare([off, on], logx)
    d_rho = float(on.get_energy_density()) - float(off.get_energy_density())
    d_P = float(on.get_pressure_density()) - float(off.get_pressure_density())
    assert d_rho < 0.0 and d_P < 0.0
    assert 1e-5 < abs(d_rho) / float(off.get_energy_density()) < 1e-2


def test_emparticle_fit_quantity_monotone_and_differentiable():
    # a well-posed 1x1 GN needs drho_EM/d(logT param) > 0: rho_EM rises with the plasma temperature.
    em = _make_em_particle(64)
    _prepare([em], -0.3)
    theta = em.net.generator_params
    theta.requires_grad_(True)
    y, _ = em.sample(1)
    g = em.fit_quantity(em.condition, y).reshape(-1)[0]
    (grad,) = torch.autograd.grad(g, theta)
    assert float(grad.reshape(-1)[0]) > 0.0  # rho_EM increases with log(T)
    # and monotone in value across a small T sweep
    vals = []
    for dlog in (-0.05, 0.0, 0.05):
        with torch.no_grad():
            theta.copy_(torch.full_like(theta, dlog))
        vals.append(float(em.fit_quantity(em.condition, em.sample(1)[0]).reshape(-1)[0]))
    assert vals[0] < vals[1] < vals[2]


# --- the energy-balance source returned as the EM species' collision step term -------------------
def test_em_step_term_source_coupling_off():
    # coupling OFF: get_collision_step_term(ip=em_ip) returns (rho_e - 3 P_e) broadcast to the dummy
    # nodes, with ZERO std (the analytic source carries no MC variance).
    em, ph, bath = _build_em_bath(em_coupling=False)
    _prepare([em, ph], -0.5)
    Ns = 4
    y1, _ = em.sample(Ns)
    term = bath.get_collision_step_term(y1, nsamples=Ns, ip=bath.em_ip)
    src = float(em.get_energy_density().mean()) - 3.0 * float(em.get_pressure_density().mean())
    assert src > 0.0  # 2 m_e^2 eta_e > 0
    st = term.step_term.reshape(-1)
    assert st.numel() == Ns and torch.allclose(st, st[0] * torch.ones_like(st))  # broadcast scalar
    assert float(st[0]) == pytest.approx(src, rel=1e-10)
    assert float(term.std.abs().max()) == 0.0  # no MC noise


def test_em_step_term_coupling_subtracts_neutrino_flux():
    # coupling ON: the source becomes (rho_e - 3 P_e) - Q with Q = sum_j drho_nu_j/dlogx from the cached
    # neutrino fluxes, and std = quadrature sum of their MC standard errors (Q is the only noisy part).
    em, ph, bath = _build_em_bath(em_coupling=True)
    _prepare([em, ph], -0.5)
    src = float(em.get_energy_density().mean()) - 3.0 * float(em.get_pressure_density().mean())
    # inject two neutrino fluxes (value, SE) as the neutrino species would cache within a Picard iterate
    bath._nu_ips = [1, 2]
    bath._nu_flux = {1: (0.030, 0.004), 2: (0.020, 0.003)}
    Q = 0.030 + 0.020
    se = math.sqrt(0.004**2 + 0.003**2)
    Ns = 4
    term = bath.get_collision_step_term(em.sample(Ns)[0], nsamples=Ns, ip=bath.em_ip)
    assert float(term.step_term.reshape(-1)[0]) == pytest.approx(src - Q, rel=1e-10)
    assert float(term.std.reshape(-1)[0]) == pytest.approx(se, rel=1e-10)  # MC SE from Q only


def test_nu_flux_of_conservation_consistent():
    # the EM sink removes exactly the energy the neutrino fit absorbs: _nu_flux_of computes
    # drho_nu/dlogx = flux_E * rho_nu with flux_E = sum(E step/q)/sum(E g/q) from the SAME (E, step, q, g)
    # the neutrino fit consumes. Cross-check the cached value against a direct hand computation.
    nu = EquilibriumParticle(
        mass=0.0, is_boson=False, temperature=1.0, dofs=2, mass0=MASS0, n_dist=100, num_quad=64
    )
    _prepare([nu], -0.5)
    em, ph, bath = _build_em_bath(em_coupling=True)
    bath.particles = torch.nn.ModuleList([em, nu, ph])  # give the bath a neutrino at ip=1 to read
    torch.manual_seed(0)
    Ns = 32
    y = torch.linspace(0.2, 6.0, Ns)
    step = 0.01 * torch.randn(Ns)  # a synthetic per-sample collision step term
    Q_cached, se_cached = bath._nu_flux_of(1, y, step)
    # direct reference on the same samples. _nu_flux_of resolves the measure from nu.g_measure
    # ("number", power=1): q is the density the fit draws under (y^2 f, via outer_log_prob), NOT
    # get_log_prob (y^2 f/E). step is already number-units (power=1 -> no convert).
    E = nu.get_energy(y).reshape(-1)
    q = nu.outer_log_prob(y).reshape(-1).exp()
    g = y**2 * nu.get_f(y).reshape(-1)
    flux_E = float((E * step / q).sum() / (E * g / q).sum())
    rho_nu = float(nu.get_energy_density().mean())
    assert Q_cached == pytest.approx(flux_E * rho_nu, rel=1e-9)
    assert se_cached > 0.0  # finite MC standard error


def test_committed_step_term_overrides_sink_flux():
    # the stepper hands back the scheme's committed term s_eff: Q follows it, while the live-iterate
    # value stays behind in _nu_flux_raw as the Q_raw - Q Picard-gap meter.
    nu = EquilibriumParticle(
        mass=0.0, is_boson=False, temperature=1.0, dofs=2, mass0=MASS0, n_dist=100, num_quad=64
    )
    em, ph, bath = _build_em_bath(em_coupling=True)
    bath.particles = torch.nn.ModuleList([em, nu, ph])
    bath._nu_ips = [1]
    _prepare([em, nu, ph], -0.5)
    torch.manual_seed(0)
    Ns, hk = 32, 500.0
    y = torch.linspace(0.2, 6.0, Ns)
    step = 0.01 * torch.randn(Ns).abs()  # one-signed: the damped flux must not merely cancel
    bath._nu_flux[1] = bath._nu_flux_raw[1] = bath._nu_flux_of(1, y, step)
    Q_raw = bath._nu_flux_raw[1][0]
    bath.set_committed_step_term(1, y, step / (1.0 + hk))
    src = float(em.get_energy_density().mean()) - 3.0 * float(em.get_pressure_density().mean())
    term = bath.get_collision_step_term(em.sample(Ns)[0], nsamples=Ns, ip=bath.em_ip)
    Q = bath._nu_flux[1][0]
    assert Q == pytest.approx(Q_raw / (1.0 + hk), rel=1e-9)  # ratio flux is linear in the step term
    assert float(term.step_term.reshape(-1)[0]) == pytest.approx(src - Q, rel=1e-10)
    assert bath._nu_flux_raw[1][0] == Q_raw  # raw value survives for the meter
    assert bath.em_source_channels()["coupling_source_raw"] == pytest.approx(Q_raw, rel=1e-12)


def test_processes_mode_ladder():
    # process-set composition per mode: "weak" = e-channels only (model-identical to the
    # deterministic reference integrations), "no_fcann"/"no_cross" drop one cross-flavour
    # nu-nu channel each; legacy modes keep their exact historical sets.
    parts = torch.nn.ModuleList(
        [
            EquilibriumParticle(
                mass=ME, is_boson=False, temperature=1.0, dofs=4, mass0=MASS0, n_dist=100
            ),
            EquilibriumParticle(
                mass=0.0, is_boson=False, temperature=1.0, dofs=2, mass0=MASS0, n_dist=100
            ),
            EquilibriumParticle(
                mass=0.0, is_boson=False, temperature=1.0, dofs=4, mass0=MASS0, n_dist=100
            ),
            EquilibriumParticle(
                mass=0.0, is_boson=True, temperature=1.0, dofs=2, mass0=MASS0, n_dist=100
            ),
        ]
    )
    expected = {
        "none": set(),
        "self": {
            NeutrinoSelfInteraction,
            NeutrinoCrossScattering,
            NeutrinoFlavourAnnihilation,
        },
        "elastic": {
            NeutrinoSelfInteraction,
            NeutrinoCrossScattering,
            NeutrinoFlavourAnnihilation,
            NeutrinoElectronScattering,
        },
        "all": {
            NeutrinoSelfInteraction,
            NeutrinoCrossScattering,
            NeutrinoFlavourAnnihilation,
            NeutrinoElectronScattering,
            NeutrinoElectronAnnihilation,
        },
        "weak": {NeutrinoElectronScattering, NeutrinoElectronAnnihilation},
        "sc": {NeutrinoElectronScattering},
        "no_fcann": {
            NeutrinoSelfInteraction,
            NeutrinoCrossScattering,
            NeutrinoElectronScattering,
            NeutrinoElectronAnnihilation,
        },
        "no_cross": {
            NeutrinoSelfInteraction,
            NeutrinoFlavourAnnihilation,
            NeutrinoElectronScattering,
            NeutrinoElectronAnnihilation,
        },
    }
    for mode, types in expected.items():
        bath = NeffNoMixing(particles=parts, mass0=MASS0, mP=1.22089e22, processes=mode)
        for ip in (1, 2):
            got = {type(p) for p in bath.process_list_by_particle.get(ip, [])}
            assert got == types, (mode, ip, got)


def test_em_particle_partner_draw_is_physical():
    # sample()/get_log_prob are moment-level dummies (y == 1, q == 1) for the outer fit; the
    # collision-partner surface must expose the real electron FD draw with its matching density
    # (bath.sample_phase_space integrates the free incoming electron leg through it).
    torch.manual_seed(0)
    em = _make_em_particle()
    em.set_logx(0.0)
    em.prepare(torch.zeros(8, 0))
    y_dummy, lp_dummy = em.sample(16)
    assert torch.all(y_dummy == 1.0) and torch.all(lp_dummy == 0.0)
    y, lp = em.sample_partner(16)
    assert y.shape == (8, 16)
    assert float(y.std()) > 0.1  # a real thermal spread, not a dummy grid
    ref = EquilibriumParticle.get_log_prob(em, y)
    assert torch.allclose(lp, ref)
    assert float(lp.std()) > 0.0  # density varies with the drawn momentum


def test_equilibrium_partner_draw_matches_sample():
    # default contract: for a physical particle the partner surface IS sample()/get_log_prob.
    torch.manual_seed(0)
    p = EquilibriumParticle(
        mass=ME, is_boson=False, temperature=1.0, dofs=4, mass0=MASS0, num_quad=64, n_dist=100
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(4, 0))
    torch.manual_seed(123)
    y1, lp1 = p.sample(8)
    torch.manual_seed(123)
    y2, lp2 = p.sample_partner(8)
    assert torch.equal(y1, y2) and torch.equal(lp1, lp2)
