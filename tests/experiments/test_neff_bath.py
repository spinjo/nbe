"""The neff bath (experiments/neff/bath.py): collision amplitudes and the EM energy source."""

import math

import pytest
import torch

from beans.kinematics import minkowski_inner
from beans.particle import EquilibriumParticle
from experiments.neff.bath import (
    NeffNoMixing,
    NeutrinoCrossScattering,
    NeutrinoElectronAnnihilation,
    NeutrinoElectronScattering,
    NeutrinoFlavourAnnihilation,
    NeutrinoSelfInteraction,
)
from experiments.neff.particle import PhotonParticle
from tests.experiments.conftest import DOFS_E, ME, em_particle

MASS0 = ME  # the comoving reference mass; the fixed background sets it to the electron's
GF = 1.1664e-11
MP = 1.221e22


def _equi(mass, dofs, is_boson=False, **kwargs):
    return EquilibriumParticle(
        mass=mass, is_boson=is_boson, temperature=1.0, dofs=dofs, mass0=MASS0, n_dist=100, **kwargs
    )


def _nu_pair(prepare=False):
    """The two massless neutrino species the nu-sector operators are built on, at a = 1."""
    parts = torch.nn.ModuleList([_equi(0.0, 2), _equi(0.0, 4)])
    for p in parts:
        p.set_logx(math.log(MASS0))
        if prepare:
            p.prepare(torch.zeros(1, 0))
    return parts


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


def _build_em_bath(num_quad=64, em_coupling=False):
    # EM species (electron) + photon bath particle (Hubble), no collisions (source-only machinery)
    em = em_particle(num_quad=num_quad)
    ph = PhotonParticle(
        em,
        mass=0.0,
        is_boson=True,
        temperature=1.0,
        dofs=2,
        mass0=MASS0,
        n_dist=100,
        num_quad=num_quad,
    )
    bath = NeffNoMixing(
        me=ME,
        GF=GF,
        particles=torch.nn.ModuleList([em, ph]),
        mP=MP,
        mass0=MASS0,
        processes="none",
        em_coupling=em_coupling,
    )
    return em, ph, bath


def _prepare(parts, logx, condition=None):
    condition = torch.zeros(1, 0) if condition is None else condition
    for p in parts:
        p.set_logx(logx)
        p.prepare(condition)


def test_amplitude_comoving_invariance():
    """The comoving amplitude of every term is invariant under the scale factor at fixed physics."""
    # |M|^2 is a dimensionless scalar, so comoving momenta y = a p, GF/a^2 and a*me must cancel
    el = em_particle()
    nu = _equi(0.0, 6)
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
            amp = term.get_amplitude(a * p_phys)
            vals.append(amp)
        for v in vals[1:]:
            torch.testing.assert_close(v, vals[0], rtol=1e-9, atol=1e-12)


def test_annihilation_cc_split_by_flavour():
    """e+e- <-> nu nubar carries the same CC enhancement as scattering: nu_e beats nu_x on shell."""
    parts = torch.nn.ModuleList(
        [
            em_particle(),
            _equi(0.0, 6),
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
    amp_e = ann_e.get_amplitude(p)
    amp_x = ann_x.get_amplitude(p)
    assert (amp_x >= -1e-9).all() and (amp_e >= -1e-9).all()
    assert (amp_e > amp_x).all()  # CC enhancement strictly positive on-shell


def test_escat_amplitude_sums_electron_and_positron_targets():
    """The scattering weight is A(e^-) + A(e^+) with the L/R swap, since one species holds both."""
    # 2 A(e^-) would only be equal for gL = gR, which the test also checks it is not
    parts = torch.nn.ModuleList(
        [
            em_particle(),
            _equi(0.0, 2),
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
            gV=gV,
            gA=gA,
            C_alpha=C,
            delta=delta,
        )
        amp = term.get_amplitude(p)
        ref = single_target(gL, gR) + single_target(gR, gL)
        torch.testing.assert_close(amp, ref, rtol=1e-10, atol=1e-12)
        assert not torch.allclose(amp, 2.0 * single_target(gL, gR), rtol=1e-3)


def test_nunu_weight_table():
    """Every nu-nu channel is 8 G_F^2 (a_s s^2 + a_u u^2) with the weights of its own mode."""
    # the u^2 term also pins the (p1 p4)(p2 p3) pairing
    parts = _nu_pair()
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
        amp = term.get_amplitude(p)
        torch.testing.assert_close(amp, 8.0 * gf2 * (a_s * s2 + a_u * u2), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "term_class, idxs_in, idxs_out",
    [(NeutrinoFlavourAnnihilation, (0, 0), (1, 1)), (NeutrinoCrossScattering, (0, 1), (0, 1))],
)
def test_nu_sector_detailed_balance_pointwise(term_class, idxs_in, idxs_out):
    """At a common temperature and energy-conserving kinematics the net rate vanishes pointwise."""
    # massless Fermi-Dirac gives f1 f2 (1-f3)(1-f4) = f3 f4 (1-f1)(1-f2) exactly, with no MC
    parts = _nu_pair(prepare=True)
    term = term_class(
        idxs_in=idxs_in, idxs_out=idxs_out, particles=parts, me=ME, GF=1e-3, flavour_weight=2.0
    )
    p = _boosted_massless_2to2(1.3, torch.linspace(0.3, 2.8, 24), beta_x=0.5)
    Lambda, Lambda_gain, Lambda_loss, _kappa = term.get_Lambda(p)
    assert torch.allclose(Lambda, torch.zeros_like(Lambda), atol=1e-12)
    assert (Lambda_gain > 0).all() and (Lambda_loss > 0).all()  # a nontrivial balance


def test_em_step_term_source_coupling_off():
    """With the coupling off the EM step term is (rho_e - 3 P_e) on every node, free of MC noise."""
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
    assert float(term.std.abs().max()) == 0.0
    assert bath.coupling_source_ips() == ()
    coupled = _build_em_bath(em_coupling=True)[2]
    coupled.nu_ips = [1]
    assert coupled.coupling_source_ips() == (1,)


def test_em_step_term_coupling_subtracts_the_quadrature_flux():
    """With the coupling on the source is (rho_e - 3 P_e) minus the flux the stepper handed over."""
    # both parts are exact quadrature, so the EM species is judged on a noise-free band
    em, ph, bath = _build_em_bath(em_coupling=True)
    _prepare([em, ph], -0.5)
    src = float(em.get_energy_density().mean()) - 3.0 * float(em.get_pressure_density().mean())
    bath.nu_ips = [1, 2]
    Ns = 4
    bath.set_coupling_source({1: torch.full((Ns,), 0.030), 2: torch.full((Ns,), 0.020)})
    term = bath.get_collision_step_term(em.sample(Ns)[0], nsamples=Ns, ip=bath.em_ip)
    assert float(term.step_term.reshape(-1)[0]) == pytest.approx(src - 0.05, rel=1e-10)
    assert float(term.std.abs().max()) == 0.0
    ch = bath.em_last
    assert ch["coupling_source"] == pytest.approx(0.05, rel=1e-12)


def test_the_em_sink_resolves_every_control_point_of_the_flux():
    """The sink is resolved per row, so a flux varying across the batch is not averaged away."""
    # collapsing it to the prior average is the Jensen error the quadrature flux exists to remove
    em, ph, bath = _build_em_bath(em_coupling=True)
    Ns = 8  # the march runs B == Ns: one outer y per control point row
    _prepare([em, ph], -0.5, condition=torch.zeros(Ns, 0))
    src = (em.get_energy_density() - 3.0 * em.get_pressure_density()).reshape(-1)
    bath.nu_ips = [1]
    q = 0.01 + 0.02 * torch.arange(Ns, dtype=src.dtype)
    bath.set_coupling_source({1: q})
    term = bath.get_collision_step_term(em.sample(1)[0].reshape(-1), nsamples=Ns, ip=bath.em_ip)
    assert torch.allclose(term.step_term.reshape(-1), src - q, rtol=1e-10)
    assert bath.em_last["coupling_source"] == pytest.approx(float(q.mean()), rel=1e-12)


def test_processes_mode_ladder():
    """Each processes mode composes its own set, from the nu-nu sector up to annihilation."""
    parts = torch.nn.ModuleList(
        [
            _equi(ME, DOFS_E),
            _equi(0.0, 2),
            _equi(0.0, 4),
            _equi(0.0, 2, is_boson=True),
        ]
    )
    expected = {
        "none": set(),
        "self": {
            NeutrinoSelfInteraction,
            NeutrinoCrossScattering,
            NeutrinoFlavourAnnihilation,
        },
        "all": {
            NeutrinoSelfInteraction,
            NeutrinoCrossScattering,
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


# --- the thermal electron mass (B21 type (a)) -----------------------------------------------------


def _thermal_nu_e_parts():
    """[electron at m_kin, massless nu] at one T, so every occupation is an equilibrium one."""
    parts = torch.nn.ModuleList([em_particle(thermal_mass=True), _equi(0.0, 2)])
    _prepare(parts, -0.3)
    return parts


def _mass2(q):
    return minkowski_inner(q, q)


@pytest.mark.parametrize("y1", [0.05, 2.0])
def test_thermal_mass_scattering_is_on_the_m_kin_shell_and_balanced(y1):
    """The sampled e legs, the amplitude's me2 and f_e share one m_kin, so C[f_eq] = 0 pointwise."""
    parts = _thermal_nu_e_parts()
    m2 = parts[0].mass ** 2
    term = NeutrinoElectronScattering(
        idxs_in=(1, 0), idxs_out=(1, 0), particles=parts, me=ME, GF=1e-3, C_alpha=1.3, delta=1.0
    )
    torch.manual_seed(1)
    with torch.no_grad():
        p, det = term.sample_phase_space(512, y1=torch.full((1, 1), y1))
        rows = p.shape[:-2]
        assert (det > 0).all()
        for leg in (1, 3):
            torch.testing.assert_close(_mass2(p[..., leg, :]), m2.expand(rows), rtol=1e-10, atol=0)
        _, me2 = term._electron_couplings(p[..., 0, :])
        torch.testing.assert_close(me2.expand(rows), m2.expand(rows), rtol=1e-12, atol=0.0)
        Lambda, gain, _, _ = term.get_Lambda(p)
        assert (Lambda.abs() <= 1e-10 * gain).all()


def test_thermal_mass_annihilation_threshold_moves_to_2_m_kin():
    """Rows above 4 m_kin^2 are on shell and balanced, rows between 4 m_vac^2 and 4 m_kin^2 are
    closed. madspace does not mask sub-threshold rows (off-shell momenta, a ~1e-10 Jacobian), so
    pin that their integrand stays negligible rather than assume it."""
    parts = _thermal_nu_e_parts()
    em = parts[0]
    term = NeutrinoElectronAnnihilation(
        idxs_in=(1, 1), idxs_out=(0, 0), particles=parts, me=ME, GF=1e-3, delta=1.0
    )
    torch.manual_seed(1)
    with torch.no_grad():
        p, det = term.sample_phase_space(4096, y1=torch.full((1, 1), 2.0))
        rows = p.shape[:-2]
        s = 2.0 * minkowski_inner(p[..., 0, :], p[..., 1, :])  # the neutrino legs are always real
        above = s >= 4 * em.mass**2
        between = (s >= 4 * em.mass_vac**2) & ~above
        assert int(above.sum()) > 0 and int(between.sum()) > 0
        assert float(det[between].max()) < 1e-6 * float(det[above].median())
        for leg in (2, 3):
            got = _mass2(p[..., leg, :])[above]
            torch.testing.assert_close(got, (em.mass**2).expand(rows)[above], rtol=1e-10, atol=0)
        Lambda, gain, _, _ = term.get_Lambda(p)
        assert (Lambda[above].abs() <= 1e-10 * gain[above]).all()
        weight = term.get_amplitude(p) * det
        leak = float((weight * Lambda)[~above].abs().sum())
        assert leak < 1e-9 * float((weight * gain)[above].sum())
