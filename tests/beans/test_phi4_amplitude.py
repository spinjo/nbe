"""NLO amplitude (experiments/phi4/amplitude.py): shape/finiteness gates and the eta scaling."""

import math

import pytest
import torch

from beans.particle import LearnedParticle
from experiments.phi4.amplitude import get_amp_NLO, master_cut1_signed

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


def _boson(mass, n_dist=8):
    return LearnedParticle(
        condition_dim=0,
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
def test_get_amp_NLO_shape_and_finite(process_type, n, idxa, idxb, Ns=3, N=5):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    particles = _prepared([1.0] * n, Ns)
    couplings = _couplings(n)
    p = _fake_p(particles, Ns, N)
    mu2 = particles[0].temperature ** 2
    cfg_NLO = {"mc_samples": 80}

    amp_NLO = get_amp_NLO(p, process_type, couplings, particles, idxa, idxb, mu2, cfg_NLO)

    assert amp_NLO.shape == (Ns, N)
    assert torch.isfinite(amp_NLO).all()
    assert not torch.is_complex(amp_NLO)


def test_loop_integral_scales_with_the_occupation():
    """The matter cut is INT dk f(k)..., so it must track the particle's own eta; the normalized
    E_q[.] the loop integral returns carries none of that scale on its own."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    particle = _boson(1.0)
    particle.prepare(torch.zeros(1, 0))
    Pabs, P0 = torch.tensor([[2.0]]), torch.tensor([[3.0]])
    torch.manual_seed(1)  # same loop draws both sides: only the eta prefactor may differ
    base, _ = master_cut1_signed(particle, particle, Pabs, P0)
    eta0 = float(particle.get_eta_density().reshape(-1)[0])

    gp = particle.net.generator_params  # uniform logit shift: doubles eta at fixed mixture shape
    gp.data.copy_(particle.generator.generator.shift_log_norm(gp.data, math.log(2.0)))
    particle.prepare(torch.zeros(1, 0))
    torch.manual_seed(1)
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

    amp = get_amp_NLO(p, "self", couplings, particles, 0, 0, mu2, {"mc_samples": 32})
    assert amp.shape == (Ns, N)
    assert torch.isfinite(amp).all()
