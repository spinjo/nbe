"""The neff bath (experiments/neff/bath.py): collision amplitudes and the EM energy source."""

import math

import pytest
import torch

from beans.kinematics import minkowski_inner
from beans.particle import EquilibriumParticle
from experiments.neff import mixing as mx
from experiments.neff.bath import (
    NeffNoMixing,
    NeutrinoElectronAnnihilation,
    NeutrinoElectronScattering,
    NeutrinoSelfInteraction,
)
from experiments.neff.particle import PhotonParticle
from tests.experiments.conftest import GF, ME, MP, em_particle, prepare

WEAK = mx.WEAK
G_E = WEAK.bilinears((0,))


def _equi(mass, dofs, is_boson=False, **kwargs):
    return EquilibriumParticle(
        mass=mass, is_boson=is_boson, temperature=1.0, dofs=dofs, mass0=ME, n_dist=100, **kwargs
    )


def _build_em_bath(em_coupling=False):
    """Electron + photon, no collisions: the source-only machinery."""
    em = em_particle()
    ph = PhotonParticle(
        em, mass=0.0, is_boson=True, temperature=1.0, dofs=2, mass0=ME, n_dist=100, num_quad=64
    )
    bath = NeffNoMixing(
        me=ME,
        GF=GF,
        particles=torch.nn.ModuleList([em, ph]),
        mP=MP,
        mass0=ME,
        processes="none",
        em_coupling=em_coupling,
    )
    return em, ph, bath


def test_amplitude_comoving_invariance():
    """|M|^2 is dimensionless, so comoving y = a p, GF/a^2 and a*me must cancel."""
    el = em_particle()
    nu = _equi(0.0, 6)
    parts = torch.nn.ModuleList([el, nu])
    kw = dict(particles=parts, me=ME, GF=1e-3)
    terms = [
        NeutrinoElectronScattering(idxs_in=(1, 0), idxs_out=(1, 0), g=G_E, **kw),
        NeutrinoElectronAnnihilation(idxs_in=(1, 1), idxs_out=(0, 0), g=G_E, **kw),
        NeutrinoSelfInteraction(idxs_in=(1, 1), idxs_out=(1, 1), n_flavours=1, **kw),
    ]
    torch.manual_seed(0)
    p_phys = torch.randn(5, 4, 4)
    for term in terms:
        vals = []
        for a in (1.0, 7.0, 0.3):
            el.set_logx(math.log(a * ME))
            vals.append(term.get_amplitude(a * p_phys))
        for v in vals[1:]:
            torch.testing.assert_close(v, vals[0], rtol=1e-9, atol=1e-12)


def test_escat_sums_electron_and_positron_targets():
    """A(e^-) + A(e^+) with the L/R swap, since one species holds both; not 2 A(e^-)."""
    parts = torch.nn.ModuleList([em_particle(), _equi(0.0, 2)])
    parts[0].set_logx(math.log(ME))
    gf2, me2 = (1e-3) ** 2, ME**2
    torch.manual_seed(1)
    p = torch.randn(64, 4, 4)
    p1, p2, p3, _ = p.unbind(dim=-2)
    s = me2 + 2.0 * (p1[..., 0] * p2[..., 0] - (p1[..., 1:] * p2[..., 1:]).sum(-1))
    t = -2.0 * (p1[..., 0] * p3[..., 0] - (p1[..., 1:] * p3[..., 1:]).sum(-1))
    u = 2.0 * me2 - s - t

    def single_target(gL, gR):
        return (
            32.0 * gf2 * (gL**2 * (s - me2) ** 2 + gR**2 * (u - me2) ** 2 + 2.0 * gL * gR * me2 * t)
        )

    for a in range(3):
        gL, gR = WEAK.g_l[a], WEAK.g_r[a]
        term = NeutrinoElectronScattering(
            idxs_in=(1, 0), idxs_out=(1, 0), particles=parts, me=ME, GF=1e-3, g=WEAK.bilinears((a,))
        )
        amp = term.get_amplitude(p)
        # the observed species' 2 states (nu, nubar) each see both targets
        ref = 2.0 * (single_target(gL, gR) + single_target(gR, gL))
        torch.testing.assert_close(amp, ref, rtol=1e-10, atol=1e-12)
        assert not torch.allclose(amp, 4.0 * single_target(gL, gR), rtol=1e-3)


def test_em_source_without_coupling():
    """(rho_e - 3 P_e) on every node, free of MC noise."""
    em, ph, bath = _build_em_bath(em_coupling=False)
    prepare([em, ph], -0.5)
    Ns = 4
    y1, _ = em.sample(Ns)
    term = bath.get_collision_step_term(y1, nsamples=Ns, ip=bath.em_ip)
    src = float(em.get_energy_density().mean()) - 3.0 * float(em.get_pressure_density().mean())
    assert src > 0.0
    st = term.step_term.reshape(-1)
    assert st.numel() == Ns and torch.allclose(st, st[0] * torch.ones_like(st))
    assert float(st[0]) == pytest.approx(src, rel=1e-10)
    assert float(term.std.abs().max()) == 0.0
    assert bath.coupling_source_ips() == ()
    coupled = _build_em_bath(em_coupling=True)[2]
    coupled.nu_ips = [1]
    assert coupled.coupling_source_ips() == (1,)


def test_em_source_subtracts_quadrature_flux_per_row():
    """Collapsing the sink to the prior average is the Jensen error the quadrature flux removes."""
    em, ph, bath = _build_em_bath(em_coupling=True)
    Ns = 8  # the march runs B == Ns: one outer y per control point row
    prepare([em, ph], -0.5, condition=torch.zeros(Ns, 0))
    src = (em.get_energy_density() - 3.0 * em.get_pressure_density()).reshape(-1)
    bath.nu_ips = [1, 2]
    q1 = 0.01 + 0.02 * torch.arange(Ns, dtype=src.dtype)
    q2 = torch.full((Ns,), 0.020)
    bath.set_coupling_source({1: q1, 2: q2})
    term = bath.get_collision_step_term(em.sample(1)[0].reshape(-1), nsamples=Ns, ip=bath.em_ip)
    assert torch.allclose(term.step_term.reshape(-1), src - q1 - q2, rtol=1e-10)
    assert float(term.std.abs().max()) == 0.0
    assert bath.em_last["coupling_source"] == pytest.approx(float((q1 + q2).mean()), rel=1e-12)


def _thermal_nu_e_parts():
    """[electron at m_kin, massless nu] at one T, so every occupation is an equilibrium one."""
    parts = torch.nn.ModuleList([em_particle(thermal_mass=True), _equi(0.0, 2)])
    prepare(parts, -0.3)
    return parts


def _mass2(q):
    return minkowski_inner(q, q)


@pytest.mark.parametrize("y1", [0.05, 2.0])
def test_thermal_mass_scattering_on_m_kin_shell_balanced(y1):
    """The sampled e legs, the amplitude's me2 and f_e share one m_kin, so C[f_eq] = 0 pointwise."""
    parts = _thermal_nu_e_parts()
    m2 = parts[0].mass ** 2
    term = NeutrinoElectronScattering(
        idxs_in=(1, 0), idxs_out=(1, 0), particles=parts, me=ME, GF=1e-3, g=G_E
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
    """Draws below s = 4 m_kin^2 have det 0; the kept ones sit on the kinetic shell."""
    parts = _thermal_nu_e_parts()
    em = parts[0]
    term = NeutrinoElectronAnnihilation(
        idxs_in=(1, 1), idxs_out=(0, 0), particles=parts, me=ME, GF=1e-3, g=G_E
    )
    torch.manual_seed(1)
    with torch.no_grad():
        p, det = term.sample_phase_space(4096, y1=torch.full((1, 1), 2.0))
        rows = p.shape[:-2]
        kept = det > 0
        assert int(kept.sum()) > 0 and int((~kept).sum()) > 0
        s = 2.0 * minkowski_inner(p[..., 0, :], p[..., 1, :])
        assert (s[kept] >= 4 * (em.mass**2).expand(rows)[kept] * (1 - 1e-12)).all()
        for leg in (2, 3):
            got = _mass2(p[..., leg, :])[kept]
            torch.testing.assert_close(got, (em.mass**2).expand(rows)[kept], rtol=1e-10, atol=0)
        Lambda, gain, _, _ = term.get_Lambda(p)
        assert (Lambda[kept].abs() <= 1e-10 * gain[kept]).all()
