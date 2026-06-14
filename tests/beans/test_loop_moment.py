import torch

from beans.particle import LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_laggauss=32)


def _massive_boson(mass=1.0, n_dist=8):
    return LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )


def test_loop_moment_external_grid(B=5, N=7):
    """Massive boson (mass_T>0): column j of the (B,N) extra_dims=1 moment equals the plain (B,) moment
    restricted to column j -> pins the extra_dims mass_T alignment."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    particle = _massive_boson(mass=1.0)
    particle.prepare(torch.zeros(B, 0))

    ext = torch.rand(B, N, 1) + 0.5  # external arg-grid, distinct per (B, N)

    def g(y):
        return ext / (1 + y**2)

    full = particle.loop_moment(g, extra_dims=1)
    assert full.shape == (B, N)
    assert torch.isfinite(full).all()

    for j in range(N):
        col = particle.loop_moment(lambda y, j=j: ext[:, j, :] / (1 + y**2), extra_dims=0)
        assert col.shape == (B,)
        torch.testing.assert_close(full[:, j], col, atol=1e-12, rtol=1e-12)


def test_loop_moment_matches_manual_general_moment(B=4):
    """loop_moment is a thin wrapper exposing the prepared (gen_params, mass_T)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(1)
    particle = _massive_boson(mass=0.7)
    particle.prepare(torch.zeros(B, 0))

    def g(y):
        return y**2

    s = particle._state
    manual = particle.generator.general_moment(s.gen_params, g, s.mass_T, extra_dims=0)
    via = particle.loop_moment(g, extra_dims=0)
    torch.testing.assert_close(via, manual, atol=0, rtol=0)
