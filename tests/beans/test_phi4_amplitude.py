"""NLO amplitude (experiments/phi4/amplitude.py): shape/finiteness gates; laggauss and mc both estimate
E_gen[integrand] so they agree within MC tolerance."""

import pytest
import torch

from beans.particle import LearnedParticle
from experiments.phi4.amplitude import get_amp_NLO

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_laggauss=32)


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
    cfg_NLO = {"strategy": strategy, "num_laggauss": 32, "mc_samples": 200}

    amp_NLO, log_prob = get_amp_NLO(p, process_type, couplings, particles, idxa, idxb, mu2, cfg_NLO)

    assert amp_NLO.shape == (Ns, N)
    assert torch.isfinite(amp_NLO).all()
    assert not torch.is_complex(amp_NLO)


def test_laggauss_self_convergence(Ns=3, N=5):
    """Loop quadrature converges as nodes increase: successive differences shrink (log integrand ->
    slow Gauss-Laguerre convergence, so monotone shrinkage is the deterministic signal, not a fixed tol)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    particles = _prepared([1.0], Ns)
    couplings = _couplings(1)
    p = _fake_p(particles, Ns, N)
    mu2 = particles[0].temperature ** 2

    def amp(nodes):
        a, _ = get_amp_NLO(
            p,
            "self",
            couplings,
            particles,
            0,
            0,
            mu2,
            {"strategy": "laggauss", "num_laggauss": nodes},
        )
        return a

    a32, a64, a128 = amp(32), amp(64), amp(128)
    d1 = (a64 - a32).abs().max()
    d2 = (a128 - a64).abs().max()
    assert torch.isfinite(a128).all()
    assert d2 < d1  # converging


@pytest.mark.parametrize("process_type,n,idxa,idxb", PROCESSES)
def test_laggauss_mc_agree(process_type, n, idxa, idxb, Ns=3, N=4):
    """High-statistics mc matches laggauss: the loop integral is the thermal (proposal-weighted) form."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    particles = _prepared([1.0] * n, Ns)
    couplings = _couplings(n)
    p = _fake_p(particles, Ns, N)
    mu2 = particles[0].temperature ** 2

    lag, _ = get_amp_NLO(
        p,
        process_type,
        couplings,
        particles,
        idxa,
        idxb,
        mu2,
        {"strategy": "laggauss", "num_laggauss": 64},
    )
    torch.manual_seed(1)
    mc, _ = get_amp_NLO(
        p,
        process_type,
        couplings,
        particles,
        idxa,
        idxb,
        mu2,
        {"strategy": "mc", "mc_samples": 15000},
    )
    torch.testing.assert_close(mc, lag, rtol=1e-1, atol=1e-4)


def test_massless_boson_B0_branch_finite(Ns=3, N=5):
    """Massless boson drives ma -> ~0, exercising the B0 massless branch; finite."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    particles = _prepared([0.0], Ns)
    couplings = _couplings(1)
    p = _fake_p(particles, Ns, N)
    mu2 = particles[0].temperature ** 2

    amp, _ = get_amp_NLO(
        p, "self", couplings, particles, 0, 0, mu2, {"strategy": "laggauss", "num_laggauss": 32}
    )
    assert amp.shape == (Ns, N)
    assert torch.isfinite(amp).all()
