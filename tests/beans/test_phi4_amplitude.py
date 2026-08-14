"""NLO amplitude (experiments/phi4/amplitude.py): shape/finiteness gates; the panel quadrature and mc
both estimate E_gen[integrand] so they agree within MC tolerance."""

import math

import pytest
import torch

from beans.particle import LearnedParticle
from experiments.phi4.amplitude import get_amp_NLO, master_cut1_signed

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


def _boson(mass, n_dist=8):
    return LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )


def _prepared(masses, Ns):
    particles = [_boson(m) for m in masses]
    for pt in particles:
        pt.prepare(torch.zeros(Ns, 0))
    return particles


def _fake_p(particles, Ns, N):
    """On-shell-ish 4-momenta (Ns, N, 4 legs, 4 components)."""
    vec = torch.randn(Ns, N, 4, 3)
    m_ref = max(pt.get_mass().max().item() for pt in particles)
    E = (vec.square().sum(-1) + m_ref**2).sqrt()
    return torch.cat([E.unsqueeze(-1), vec], dim=-1)


def _couplings(n):
    return {(i, j): 0.5 + 0.1 * (i + j) for i in range(n) for j in range(n)}


# (process_type, n_particles, idxa, idxb)
PROCESSES = [
    ("self", 1, 0, 0),
    ("annihilation", 2, 0, 1),
    ("scattering", 2, 0, 1),
]


@pytest.mark.parametrize("process_type,n,idxa,idxb", PROCESSES)
@pytest.mark.parametrize("strategy", ["laggauss", "mc"])
def test_get_amp_NLO_shape_and_finite(process_type, n, idxa, idxb, strategy, Ns=3, N=5):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    particles = _prepared([1.0] * n, Ns)
    couplings = _couplings(n)
    p = _fake_p(particles, Ns, N)
    mu2 = particles[0].temperature ** 2
    cfg_NLO = {"strategy": strategy, "num_quad": 32, "mc_samples": 80}

    amp_NLO = get_amp_NLO(p, process_type, couplings, particles, idxa, idxb, mu2, cfg_NLO)

    assert amp_NLO.shape == (Ns, N)
    assert torch.isfinite(amp_NLO).all()
    assert not torch.is_complex(amp_NLO)


def test_laggauss_self_convergence(Ns=3, N=5):
    """Loop quadrature converges as nodes per panel increase: successive differences shrink."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    particles = _prepared([1.0], Ns)
    couplings = _couplings(1)
    p = _fake_p(particles, Ns, N)
    mu2 = particles[0].temperature ** 2

    def amp(nodes):
        a = get_amp_NLO(
            p,
            "self",
            couplings,
            particles,
            0,
            0,
            mu2,
            {"strategy": "laggauss", "num_quad": nodes},
        )
        return a

    a16, a32, a64 = amp(16), amp(32), amp(64)
    d1 = (a32 - a16).abs().max()
    d2 = (a64 - a32).abs().max()
    assert torch.isfinite(a64).all()
    assert d2 < d1  # converging


@pytest.mark.parametrize("process_type,n,idxa,idxb", PROCESSES)
def test_laggauss_mc_agree(process_type, n, idxa, idxb, Ns=3, N=4):
    """High-statistics mc matches the panel quadrature: both estimate E_q[integrand] over the same
    bare generator measure."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    particles = _prepared([1.0] * n, Ns)
    couplings = _couplings(n)
    p = _fake_p(particles, Ns, N)
    mu2 = particles[0].temperature ** 2

    with torch.no_grad():  # the production collision path is no_grad too
        lag = get_amp_NLO(
            p,
            process_type,
            couplings,
            particles,
            idxa,
            idxb,
            mu2,
            {"strategy": "laggauss", "num_quad": 64},
        )
        torch.manual_seed(1)
        mc = get_amp_NLO(
            p,
            process_type,
            couplings,
            particles,
            idxa,
            idxb,
            mu2,
            {"strategy": "mc", "mc_samples": 4000},
        )
    torch.testing.assert_close(mc, lag, rtol=1e-1, atol=1e-4)


def test_laggauss_mc_agree_for_a_fermion(Ns=2, N=3):
    """mc must draw from the BARE generator, as laggauss integrates against: a fermion's sample()
    applies a Pauli rejection, i.e. a different density, and only a fermion can see the difference."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    particle = LearnedParticle(
        num_rho=0,
        mass=1.0,
        is_boson=False,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=8, **GEN_KWARGS),
    )
    particle.prepare(torch.zeros(Ns, 0))
    p = _fake_p([particle], Ns, N)
    Pabs = p[..., 0, 1:].norm(dim=-1)
    P0 = p[..., 0, 0]

    with torch.no_grad():
        lag, _ = master_cut1_signed(
            particle, particle, Pabs, P0, cfg_NLO={"strategy": "laggauss", "num_quad": 64}
        )
        torch.manual_seed(1)
        mc, _ = master_cut1_signed(
            particle, particle, Pabs, P0, cfg_NLO={"strategy": "mc", "mc_samples": 20000}
        )
    torch.testing.assert_close(mc, lag, rtol=5e-2, atol=1e-6)


def test_loop_integral_scales_with_the_occupation():
    """The matter cut is INT dk f(k)..., so it must track the particle's own eta; the normalized
    E_q[.] the integrators return carries none of that scale on its own."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    particle = _boson(1.0)
    particle.prepare(torch.zeros(1, 0))
    Pabs, P0 = torch.tensor([[2.0]]), torch.tensor([[3.0]])
    base, _ = master_cut1_signed(particle, particle, Pabs, P0)
    eta0 = float(particle.get_eta_density().reshape(-1)[0])

    particle.apply_eta_log_shift(math.log(2.0))  # doubles eta at fixed mixture shape
    particle.prepare(torch.zeros(1, 0))
    scaled, _ = master_cut1_signed(particle, particle, Pabs, P0)
    assert float(particle.get_eta_density().reshape(-1)[0]) == pytest.approx(2 * eta0)
    assert float(scaled.reshape(-1)[0]) == pytest.approx(2 * float(base.reshape(-1)[0]), rel=1e-6)


def test_massless_boson_B0_branch_finite(Ns=3, N=5):
    """Massless boson drives ma -> ~0, exercising the B0 massless branch; finite."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    particles = _prepared([0.0], Ns)
    couplings = _couplings(1)
    p = _fake_p(particles, Ns, N)
    mu2 = particles[0].temperature ** 2

    amp = get_amp_NLO(
        p, "self", couplings, particles, 0, 0, mu2, {"strategy": "laggauss", "num_quad": 32}
    )
    assert amp.shape == (Ns, N)
    assert torch.isfinite(amp).all()
