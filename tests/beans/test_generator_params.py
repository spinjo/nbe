import math

import pytest
import torch

from beans.generator import GammaMixture, RelativeKineticEnergyGenerator

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1)


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def _gamma(n_dist):
    return GammaMixture(n_dist=n_dist, **GEN_KWARGS)


@pytest.mark.parametrize("n_dist", [1, 8, 50])
def test_log_prob_matches_manual_unpack(n_dist):
    """log_prob(y) (cache form, batched params (B, Na)) matches the hand-computed mixture."""
    gm = _gamma(n_dist)
    params = torch.randn(4, gm.num_params)
    gm.prepare(params)

    y = torch.linspace(0.05, 8.0, 64).unsqueeze(0).expand(4, -1)  # (4, 64)
    lp = gm.log_prob(y)

    log_w, conc, rate = gm._unpack_params(params)
    z = y.unsqueeze(-1)
    expected = gm._mixture_log_prob(z, log_w.unsqueeze(1), conc.unsqueeze(1), rate.unsqueeze(1))
    assert lp.shape == (4, 64)
    torch.testing.assert_close(lp, expected)


def test_log_prob_functional_call_substitutes_params():
    """functional_call substitutes the params buffer per-sample; (Na,)/scalar leaf matches a manual unpack+compute"""
    gm = _gamma(8)
    Ns = 16
    params_ps = 0.3 * torch.randn(Ns, gm.num_params)
    y = torch.linspace(0.1, 5.0, Ns)

    # batched substitution: (Ns, Na) params, (Ns,) y -> (Ns,)
    lp_batched = torch.func.functional_call(gm, {"params": params_ps}, (y,))
    log_w, conc, rate = gm._unpack_params(params_ps)
    expected = gm._mixture_log_prob(y.unsqueeze(-1), log_w, conc, rate)
    assert lp_batched.shape == (Ns,)
    torch.testing.assert_close(lp_batched, expected)

    # per-sample (vmap leaf): (Na,) params, scalar y -> scalar
    for s in (0, Ns // 2, Ns - 1):
        scalar = torch.func.functional_call(gm, {"params": params_ps[s]}, (y[s],))
        assert scalar.shape == ()
        torch.testing.assert_close(scalar, lp_batched[s])


def test_log_prob_vmap_grad_finite_and_matches_fd():
    """grad_and_value+vmap over functional_call substitution yields the J_alpha and matches FD."""
    gm = _gamma(4)  # Na = 12, small for a fast FD sweep
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=1.3)
    rkeg.mass_T = torch.zeros(())
    Ns, Na = 10, gm.num_params
    params_ps = 0.3 * torch.randn(Ns, Na)
    y = torch.linspace(0.1, 5.0, Ns)

    def f_scalar(p, yy):
        return torch.func.functional_call(
            rkeg,
            {"generator.params": p, "mass_T": torch.zeros((), dtype=p.dtype, device=p.device)},
            (yy,),
        ).exp()

    J_alpha, f_val = torch.func.vmap(torch.func.grad_and_value(f_scalar, argnums=0))(params_ps, y)
    assert J_alpha.shape == (Ns, Na)
    assert torch.isfinite(J_alpha).all()

    eps = 1e-6
    J_fd = torch.zeros(Ns, Na)
    for j in range(Na):
        dp_plus = params_ps.clone()
        dp_plus[:, j] += eps
        dp_minus = params_ps.clone()
        dp_minus[:, j] -= eps
        f_plus = torch.func.vmap(f_scalar)(dp_plus, y)
        f_minus = torch.func.vmap(f_scalar)(dp_minus, y)
        J_fd[:, j] = (f_plus - f_minus) / (2 * eps)
    torch.testing.assert_close(J_alpha, J_fd, atol=1e-5, rtol=1e-4)


def test_rkeg_massless_cancellation():
    """At mass_T=0 the RKEG transform reduces to gm.log_prob(y/T) - log T."""
    gm = _gamma(8)
    T = 1.5
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=T)
    params = torch.randn(gm.num_params)
    gm.prepare(params)
    rkeg.mass_T = torch.zeros(())

    Ns = 50
    y = torch.linspace(0.05, 8.0, Ns)
    lhs = rkeg.log_prob(y)
    rhs = gm.log_prob(y / T) - math.log(T)
    torch.testing.assert_close(lhs, rhs)


@pytest.mark.parametrize("n_dist", [1, 8])
def test_log_prob_params_matches_log_prob(n_dist):
    """log_prob_params (sample-aligned pure twin) matches the cached log_prob, batched and per-sample under vmap."""
    gm = _gamma(n_dist)
    Ns = 16
    params_ps = 0.3 * torch.randn(Ns, gm.num_params)
    y = torch.linspace(0.1, 5.0, Ns)

    lp = gm.log_prob_params(params_ps, y)
    expected = torch.func.functional_call(gm, {"params": params_ps}, (y,))
    assert lp.shape == (Ns,)
    torch.testing.assert_close(lp, expected, rtol=0, atol=0)

    lp_vmap = torch.func.vmap(gm.log_prob_params)(params_ps, y)
    torch.testing.assert_close(lp_vmap, expected)


@pytest.mark.parametrize("mass_T_val", [0.0, 0.7])
def test_rkeg_log_prob_params_matches_log_prob(mass_T_val):
    """RKEG.log_prob_params (explicit params + mass_T) matches the prepared stateful log_prob, incl. mass_T != 0."""
    gm = _gamma(8)
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=1.3)
    Ns = 16
    params = torch.randn(gm.num_params)
    rkeg.prepare(params, torch.tensor(mass_T_val))

    y = torch.linspace(0.05, 6.0, Ns)
    expected = rkeg.log_prob(y)

    mass_T = torch.full((Ns,), mass_T_val)
    lp = rkeg.log_prob_params(params.expand(Ns, -1), y, mass_T)
    torch.testing.assert_close(lp, expected)

    lp_vmap = torch.func.vmap(rkeg.log_prob_params)(params.expand(Ns, -1), y, mass_T)
    torch.testing.assert_close(lp_vmap, expected)


def test_rkeg_log_prob_params_grad_finite():
    """vmap(grad) of exp(log_prob_params) wrt params is finite (the natgrad J row primitive)."""
    gm = _gamma(4)
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=1.3)
    Ns, Na = 10, gm.num_params
    params_ps = 0.3 * torch.randn(Ns, Na)
    y = torch.linspace(0.1, 5.0, Ns)
    mass_T = torch.zeros(Ns)

    def prob(p, yy, m):
        return rkeg.log_prob_params(p, yy, m).exp()

    J, p_hat = torch.func.vmap(torch.func.grad_and_value(prob, argnums=0))(params_ps, y, mass_T)
    assert J.shape == (Ns, Na)
    assert torch.isfinite(J).all() and torch.isfinite(p_hat).all()


def test_sample_uses_self_params():
    """sample() draws from self.params; the same params -> same RNG -> same draws."""
    gm = _gamma(8)
    params = torch.randn(4, gm.num_params)
    nsamples = 100

    gm.prepare(params)
    torch.manual_seed(0)
    y0 = gm.sample(nsamples)
    gm.prepare(params)
    torch.manual_seed(0)
    y1 = gm.sample(nsamples)
    assert y0.shape == (4, nsamples)
    assert (y0 > 0).all()
    torch.testing.assert_close(y0, y1, rtol=0, atol=0)


@pytest.mark.parametrize("power", [1, 2.5, 7])
def test_power_moment_uses_self_params(power):
    """power_moment(power) reads self.params; matches a manual unpack+compute."""
    gm = _gamma(8)
    params = torch.randn(4, gm.num_params)
    gm.prepare(params)

    log_w, conc, rate = gm._unpack_params(params)
    expected = gm._power_moment(power, log_w.exp(), conc, rate)
    torch.testing.assert_close(gm.power_moment(power), expected, rtol=0, atol=0)


def test_general_moment_uses_self_params():
    """general_moment(g) reads self.params; matches a manual unpack+compute."""
    gm = _gamma(8)
    params = torch.randn(4, gm.num_params)
    gm.prepare(params)

    def g_func(y):
        return y**2 + y.clamp(min=gm.y_min).log()

    log_w, conc, rate = gm._unpack_params(params)
    expected = gm._general_moment(g_func, log_w.exp(), conc, rate)
    torch.testing.assert_close(gm.general_moment(g_func), expected, rtol=0, atol=0)
