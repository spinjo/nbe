"""T2e of NEFF_MIXING_PLAN.md: the SignedLearnedParticle representation -- the pointwise coverage
bound, exact envelope normalization, signed analytic moments, linearity in the amplitudes, and the
full-rank Jacobian at the constructed zero."""

import math

import pytest
import torch

from beans.particle import LearnedParticle
from parked.signed_particle import SignedLearnedParticle


def _donor(n_dist=8, seed=0):
    torch.manual_seed(seed)
    p = LearnedParticle(
        mass=0.0,
        is_boson=False,
        temperature=1.0,
        dofs=2,
        mass0=0.511,
        generator_kwargs={"n_dist": n_dist, "conc_floor": 0.5, "rate_floor": 0.01},
    )
    p.set_logx(-2.0)
    return p


def _signed(donor, eps_floor=1e-3, **install):
    s = SignedLearnedParticle(
        mass=0.0,
        temperature=1.0,
        dofs=2,
        mass0=0.511,
        eps_floor=eps_floor,
        generator_kwargs={"n_dist": donor.generator.generator.n_dist},
    )
    s.set_logx(-2.0)
    s.install_dictionary(donor, **install)
    return s


def _prepared(s, condition=None):
    condition = torch.zeros(1, 0) if condition is None else condition
    s.prepare(condition)
    return s


def _set_amplitudes(s, a):
    with torch.no_grad():
        s.net.generator_params.copy_(torch.as_tensor(a, dtype=s.net.generator_params.dtype))


@pytest.fixture(autouse=True)
def dtype64():
    # per test: conftest's autouse guard restores the pre-test dtype after EVERY test, so a
    # module-scoped setting would only survive the first one
    torch.set_default_dtype(torch.float64)
    yield


def test_dictionary_dedups_and_augments(dtype64):
    donor = _donor(n_dist=8)
    s = _signed(donor, rate_scales=(0.8, 1.25), conc_shifts=(-0.5, 0.5))
    # 8 distinct donor components x (1 base + 2 rate + 2 conc variants)
    assert s.n_dict == 8 * 5
    assert s._floor_w.sum().item() == pytest.approx(1.0)
    assert s._dict_raw.shape == (s.n_dict, 2)


def test_dedup_drops_duplicate_donor_components(dtype64):
    donor = _donor(n_dist=6)
    with torch.no_grad():  # make components 1..5 exact copies of component 0
        gp = donor.net.generator_params.reshape(-1, 3)
        gp[1:, 1:] = gp[0, 1:]
    s = _signed(donor, rate_scales=(), conc_shifts=())
    assert s.n_dict == 1


def test_constructed_zero_is_exact_and_the_envelope_still_samples(dtype64):
    s = _prepared(_signed(_donor()))
    y = torch.linspace(0.05, 12.0, 200).reshape(1, -1)
    assert float(s.signed_g(y).abs().max()) == 0.0
    assert float(s.get_f(y).abs().max()) == 0.0
    env = s.envelope_g(y)
    assert bool((env > 0).all())
    ys, _ = s.sample(64)
    assert ys.shape == (1, 64) and bool(torch.isfinite(ys).all())


def test_envelope_covers_the_signed_state_pointwise(dtype64):
    s = _prepared(_signed(_donor(seed=3)))
    torch.manual_seed(7)
    _set_amplitudes(s, torch.randn(s.n_dict) * 0.4)
    s.prepare(torch.zeros(1, 0))
    y = torch.logspace(-2.5, 1.4, 400).reshape(1, -1)
    assert bool((s.envelope_g(y) >= s.signed_g(y).abs() - 1e-15).all())
    # the eps floor keeps the bound STRICT, so the IS ratio never reaches 1
    assert float((s.signed_g(y).abs() / s.envelope_g(y)).max()) < 1.0


def test_envelope_density_is_exactly_normalized_and_matches_the_sampler(dtype64):
    s = _prepared(_signed(_donor(seed=5)))
    torch.manual_seed(11)
    _set_amplitudes(s, torch.randn(s.n_dict) * 0.3)
    s.prepare(torch.zeros(1, 0))
    # int exp(get_log_prob) dy == 1 on a fine trapezoid grid
    y = torch.linspace(1e-4, 60.0, 400001).reshape(1, -1)
    q = s.get_log_prob(y).exp()
    assert float(torch.trapezoid(q, y).item()) == pytest.approx(1.0, rel=2e-4)
    # and the drawn sample's empirical mean matches the density's analytic mean
    ys, _ = s.sample(200000)
    mean_num = float(torch.trapezoid(q * y, y))
    assert float(ys.mean()) == pytest.approx(mean_num, rel=0.02)


def test_signed_g_is_linear_in_the_amplitudes(dtype64):
    s = _prepared(_signed(_donor(seed=2)))
    torch.manual_seed(13)
    a1, a2 = (torch.randn(s.n_dict) * 0.3 for _ in range(2))
    y = torch.logspace(-2, 1.2, 120).reshape(1, -1)

    def g_of(a):
        _set_amplitudes(s, a)
        s.prepare(torch.zeros(1, 0))
        return s.signed_g(y).clone()

    g1, g2, g12 = g_of(a1), g_of(a2), g_of(a1 + a2)
    assert torch.allclose(g12, g1 + g2, atol=1e-12 * float(g12.abs().max()))


def test_fit_quantity_matches_signed_g_and_has_full_rank_jacobian_at_zero(dtype64):
    s = _prepared(_signed(_donor(seed=4)))
    condition = torch.zeros(6, 0)
    s.prepare(condition)
    y = torch.logspace(-1.5, 1.0, 6)
    got = s.fit_quantity(condition, y)
    assert torch.allclose(got, s.signed_g(y.reshape(-1, 1)).reshape(-1), rtol=1e-12)

    # dg/da_k = phi_k(y) != 0: at a = 0 the march wakes up with a full-rank Jacobian
    p = s.net.generator_params
    g = s.fit_quantity(condition, y)
    jac = torch.stack([torch.autograd.grad(g[i], p, retain_graph=True)[0] for i in range(6)])
    assert jac.shape == (6, s.n_dict)
    assert torch.linalg.matrix_rank(jac) == 6
    assert torch.allclose(jac, s.basis(y.reshape(-1, 1)).squeeze(1), rtol=1e-10)


def test_signed_moments_match_numerical_quadrature(dtype64):
    s = _prepared(_signed(_donor(seed=6)))
    torch.manual_seed(17)
    _set_amplitudes(s, torch.randn(s.n_dict) * 0.25)
    s.prepare(torch.zeros(1, 0))
    y = torch.linspace(1e-5, 200.0, 400001).reshape(1, -1)
    g = s.signed_g(y)  # = y^2 f
    E = s.get_energy(y)
    pre = s.dofs / (2 * math.pi**2)
    # a near-cancelling signed moment keeps ABSOLUTE, not relative, accuracy: normalize each
    # comparison by the same integral taken on |g| (the scale the quadrature actually resolves)
    for got, integrand in (
        (s.get_number_density(), g),
        (s.get_energy_density(), E * g),
        (s.get_pressure_density(), g * y**2 / (3 * E)),
        (s.get_eta_density(), 0.5 * g / E),
    ):
        want = pre * float(torch.trapezoid(integrand, y))
        # num_quad=16 Gauss-Laguerre resolves the non-integer zeta^(c-1) kernel to ~1e-3 relative
        # (the framework's standing moment accuracy); a signed moment keeps that as an ABSOLUTE
        # error on the |g| scale, so normalize by it rather than by the near-cancelling result.
        scale = pre * float(torch.trapezoid(integrand.abs(), y))
        assert abs(float(got) - want) < 1e-5 * scale


def test_signed_moments_reduce_to_the_envelope_machinery_when_positive(dtype64):
    # with a >= 0 and a negligible floor the signed state IS its envelope, so every signed moment
    # must reproduce the validated LearnedParticle result. The signed side is an exact Gamma closed
    # form while the parent's number/eta go through 16-node quadrature, so agreement is at the
    # framework's standing moment accuracy, not at machine precision.
    s = _prepared(_signed(_donor(seed=7), eps_floor=1e-14))
    torch.manual_seed(29)
    _set_amplitudes(s, torch.rand(s.n_dict) * 0.3)
    s.prepare(torch.zeros(1, 0))
    for signed_get, parent_get in (
        (s.get_number_density, LearnedParticle.get_number_density),
        (s.get_energy_density, LearnedParticle.get_energy_density),
        (s.get_pressure_density, LearnedParticle.get_pressure_density),
        (s.get_eta_density, LearnedParticle.get_eta_density),
    ):
        assert float(signed_get()) == pytest.approx(float(parent_get(s)), rel=1e-4)


def test_signed_moments_flip_sign_with_the_amplitudes(dtype64):
    s = _prepared(_signed(_donor(seed=8)))
    torch.manual_seed(19)
    a = torch.randn(s.n_dict) * 0.2
    _set_amplitudes(s, a)
    s.prepare(torch.zeros(1, 0))
    n_pos = float(s.get_number_density())
    _set_amplitudes(s, -a)
    s.prepare(torch.zeros(1, 0))
    assert float(s.get_number_density()) == pytest.approx(-n_pos, rel=1e-12)


def test_weight_quantity_is_the_positive_envelope(dtype64):
    s = _prepared(_signed(_donor(seed=9)))
    torch.manual_seed(23)
    _set_amplitudes(s, torch.randn(s.n_dict) * 0.5)
    s.prepare(torch.zeros(1, 0))
    y = torch.logspace(-2, 1.2, 50)
    g = s.fit_quantity(torch.zeros(50, 0), y)
    w = s.weight_quantity(g, y)
    assert bool((g < 0).any()), "the test state must actually be signed"
    assert bool((w > 0).all())
    assert torch.allclose(w, s.envelope_g(y.reshape(-1, 1)).reshape(-1), rtol=1e-12)


def test_moment_floors_are_positive_and_meaningless_surfaces_raise(dtype64):
    s = _prepared(_signed(_donor(seed=10)))
    assert s.number_floor() > 0.0 and s.energy_floor() > 0.0
    assert s.supports_pins is False
    assert s.in_energy_budget is False
    for call in (lambda: s._equilibrium_f(torch.ones(3)), s.get_Fdeg):
        with pytest.raises(NotImplementedError):
            call()


def test_default_particles_keep_the_hook_defaults(dtype64):
    p = _prepared(_donor(seed=12), torch.zeros(1, 0))
    y = torch.logspace(-1, 1, 20)
    g = p.fit_quantity(torch.zeros(20, 0), y)
    assert p.weight_quantity(g, y) is g  # pure passthrough: byte-identical arithmetic
    assert p.number_floor() == 0.0 and p.energy_floor() == 0.0
    assert p.in_energy_budget is True


def test_conc_power_augmentation_is_an_exact_z_power_tilt(dtype64):
    # Gamma(c, r) * z^k is Gamma(c+k, r): the conc_powers augmentation must land on conc+k EXACTLY
    donor = _donor(n_dist=5, seed=21)
    s = _signed(donor, rate_scales=(), conc_shifts=(), conc_powers=(1, 3))
    inner = s.generator.generator
    n_base = s.n_dict // 3
    assert s.n_dict == 3 * n_base
    conc = s._dict_conc
    base = conc[:n_base]
    for j, k in enumerate((1, 3), start=1):
        want = (base + k).clamp(max=inner._conc_max)
        assert torch.allclose(conc[j * n_base : (j + 1) * n_base], want, rtol=1e-9)
    assert torch.allclose(s._dict_rate[n_base:], s._dict_rate[:n_base].repeat(2), rtol=1e-12)
