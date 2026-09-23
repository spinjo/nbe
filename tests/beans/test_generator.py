"""GammaMixture and RelativeKineticEnergyGenerator: log_prob, moments, sampling and layouts."""

import math

import numpy as np
import pytest
import torch
from scipy.special import gammaln

from beans.generator import GammaMixture, RelativeKineticEnergyGenerator, align_row_params
from beans.quadrature import resolve_use_hermgauss

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1)


def _gamma(n_dist, **kw):
    return GammaMixture(n_dist=n_dist, **GEN_KWARGS, **kw)


@pytest.mark.parametrize("n_dist", [1, 100])
@pytest.mark.parametrize("power", [2, 9])
def test_general_moment_is_exact_on_polynomials(n_dist, power):
    """The Laguerre general_moment reproduces the analytic power_moment on y^power."""
    torch.manual_seed(0)
    gm = GammaMixture(n_dist=n_dist, num_quad=16, conc_mean=2, conc_std=1, rate_mean=1, rate_std=1)
    params = torch.randn(16, gm.num_params)
    exact = gm.power_moment(params, power)
    quad = gm.general_moment(params, lambda y: y**power, use_hermgauss=False)
    torch.testing.assert_close(exact, quad, atol=1e-3, rtol=1e-5)


def test_rate_floor_bounds_broad_components():
    """rate_floor > 0 clamps every rate to at least rate_floor * rate_mean."""
    n_dist, rate_mean = 4, 2.0
    params = torch.zeros(1, 3 * n_dist)
    params[..., 1::3] = -50.0  # rate channel -> ~0 without a floor
    _, _, rate = GammaMixture(n_dist=n_dist, rate_mean=rate_mean, rate_floor=0.1)._unpack_params(
        params
    )
    assert (rate >= 0.1 * rate_mean - 1e-12).all()
    _, _, rate0 = GammaMixture(n_dist=n_dist, rate_mean=rate_mean)._unpack_params(params)
    assert rate0.min() < 1e-10


def test_sample_matches_analytic_mean_at_high_nsamples():
    """The sampler's mean converges to the analytic first moment."""
    torch.manual_seed(3)
    gm = GammaMixture(n_dist=6, conc_mean=2, conc_std=1, rate_mean=1, rate_std=1)
    params = torch.randn(4, gm.num_params)
    mc = gm.sample(params, 200_000).mean(dim=-1)
    torch.testing.assert_close(mc, gm.power_moment(params, 1.0), rtol=2e-2, atol=1e-3)


@pytest.mark.parametrize("power", [1, 2.5, 7])
def test_power_moment_matches_the_closed_form(power):
    """power_moment equals sum_d w_d Gamma(c_d+k)/(Gamma(c_d) r_d^k) evaluated with scipy."""
    gm = _gamma(8)
    params = torch.randn(4, gm.num_params)
    log_w, conc, rate = (t.double().numpy() for t in gm._unpack_params(params))
    expected = (np.exp(log_w + gammaln(conc + power) - gammaln(conc)) * rate**-power).sum(-1)
    torch.testing.assert_close(
        gm.power_moment(params, power).double(), torch.from_numpy(expected), rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("mass_T_val", [None, 0.0, 0.7])
def test_log_prob_batched_matches_per_sample_vmap(mass_T_val):
    """log_prob on (Ns, Na) params and (Ns,) y equals the per-sample form under vmap."""
    torch.manual_seed(0)
    gm = _gamma(8)
    Ns = 16
    params = 0.3 * torch.randn(Ns, gm.num_params)
    y = torch.linspace(0.05, 6.0, Ns)
    if mass_T_val is None:
        fn, args = gm.log_prob, (params, y)
    else:
        rkeg = RelativeKineticEnergyGenerator(gm, temperature=1.3)
        fn, args = rkeg.log_prob, (params, y, torch.full((Ns,), mass_T_val))
    lp = fn(*args)
    assert lp.shape == (Ns,)
    torch.testing.assert_close(torch.func.vmap(fn)(*args), lp, rtol=1e-14, atol=0)
    assert fn(*(a[3] for a in args)).shape == ()


def test_log_prob_vmap_grad_matches_fd():
    """vmap(grad_and_value) of exp(log_prob) wrt params gives the finite-difference J_alpha row."""
    gm = _gamma(4)
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=1.3)
    Ns, Na = 10, gm.num_params
    params = 0.3 * torch.randn(Ns, Na)
    y = torch.linspace(0.1, 5.0, Ns)
    mass_T = torch.zeros(Ns)

    def f_scalar(p, yy, m):
        return rkeg.log_prob(p, yy, m).exp()

    J, f_val = torch.func.vmap(torch.func.grad_and_value(f_scalar, argnums=0))(params, y, mass_T)
    assert torch.isfinite(J).all() and torch.isfinite(f_val).all()
    eps = 1e-6
    J_fd = torch.zeros(Ns, Na)
    for j in range(Na):
        dp = torch.zeros(Na)
        dp[j] = eps
        f_plus = torch.func.vmap(f_scalar)(params + dp, y, mass_T)
        f_minus = torch.func.vmap(f_scalar)(params - dp, y, mass_T)
        J_fd[:, j] = (f_plus - f_minus) / (2 * eps)
    torch.testing.assert_close(J, J_fd, atol=1e-5, rtol=1e-4)


def test_rkeg_massless_cancellation():
    """At mass_T=0 the RKEG transform reduces to gm.log_prob(y/T) - log T."""
    gm = _gamma(8)
    T = 1.5
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=T)
    params = torch.randn(gm.num_params)
    y = torch.linspace(0.05, 8.0, 50)
    lhs = rkeg.log_prob(params, y, torch.zeros(()))
    torch.testing.assert_close(lhs, gm.log_prob(params, y / T) - math.log(T))


@pytest.mark.parametrize("mass_T_val", [None, 0.0, 0.7])
def test_general_moment_batched_matches_per_sample_vmap(mass_T_val):
    """general_moment on (B, Na) params equals the per-sample (Na,) form under vmap."""
    torch.manual_seed(0)
    gm = _gamma(6)
    params = 0.3 * torch.randn(3, gm.num_params)
    if mass_T_val is None:

        def fn(p, m):
            return gm.general_moment(p, lambda y: y**2 + torch.exp(-y), use_hermgauss=False)

    else:
        rkeg = RelativeKineticEnergyGenerator(gm, temperature=1.3)

        def fn(p, m):
            return rkeg.general_moment(p, torch.log1p, m, use_hermgauss=False)

    mass_T = torch.full((3, 1), 0.0 if mass_T_val is None else mass_T_val)
    ref = fn(params, mass_T)
    torch.testing.assert_close(torch.func.vmap(fn)(params, mass_T.squeeze(-1)), ref)


def test_rkeg_general_moment_mask_is_per_batch_row():
    """A per-row use_hermgauss mask routes each row to its own rule, also for (B, 1) mass_T."""
    torch.manual_seed(0)
    gm = _gamma(6, quadrature="adaptive")
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=1.3)
    params = 0.3 * torch.randn(2, gm.num_params)
    mass_T = torch.tensor([0.05, 5.0])  # below / above MT_CRIT
    mask = resolve_use_hermgauss(gm.quadrature, mass_T=mass_T)

    def g_func(y):
        return y.clamp(min=1e-30).sqrt()  # sqrt branch: the two rules differ

    lag = rkeg.general_moment(params, g_func, mass_T, use_hermgauss=False)
    herm = rkeg.general_moment(params, g_func, mass_T, use_hermgauss=True)
    assert (lag - herm).abs().max() > 1e-6
    out = rkeg.general_moment(params, g_func, mass_T, use_hermgauss=mask)
    torch.testing.assert_close(out, torch.where(mask, herm, lag), rtol=0, atol=0)
    out2d = rkeg.general_moment(params, g_func, mass_T.reshape(-1, 1), use_hermgauss=mask)
    assert out2d.shape == out.shape
    torch.testing.assert_close(out2d, out, rtol=0, atol=0)


@pytest.mark.parametrize("use_hermgauss", [False, True])
def test_rkeg_general_moment_grad_finite(use_hermgauss):
    """vmap(grad) through the quadrature is finite and non-zero."""
    torch.manual_seed(0)
    gm = _gamma(4)
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=1.0)
    params = 0.3 * torch.randn(3, gm.num_params)
    mass_T = torch.tensor([0.0, 0.5, 1.0])

    def moment(p, m):
        return rkeg.general_moment(p, lambda y: 1 / (1 + y**2), m, use_hermgauss)

    grads = torch.func.vmap(torch.func.grad(moment))(params, mass_T)
    assert grads.isfinite().all() and grads.abs().sum() > 0


def test_align_row_params_padding_preserves_the_mixture_sum():
    """align_row_params only pads axes that broadcast away, so the mixture sum is unchanged."""
    torch.manual_seed(30)
    n_dist, R = 6, 4
    lw = torch.log_softmax(torch.randn(n_dist), -1)
    conc = torch.rand(n_dist) + 1
    rate = torch.rand(n_dist) + 0.5
    z1 = torch.rand(20)
    lw2, c2, r2 = align_row_params(lw, conc, rate, z1)
    ref_direct = (lw.exp() * torch.special.gammainc(conc, rate * z1.unsqueeze(-1))).sum(-1)
    ref_padded = (lw2.exp() * torch.special.gammainc(c2, r2 * z1.unsqueeze(-1))).sum(-1)
    torch.testing.assert_close(ref_padded, ref_direct, rtol=0, atol=0)

    lwr = torch.log_softmax(torch.randn(R, n_dist), -1)
    concr = torch.rand(R, n_dist) + 1
    rater = torch.rand(R, n_dist) + 0.5
    assert torch.equal(align_row_params(lwr, concr, rater, torch.rand(R))[0], lwr)
    zr3 = torch.rand(R, 9, 16)
    lwr3, cr3, rr3 = align_row_params(lwr, concr, rater, zr3)
    assert lwr3.shape == (R, 1, 1, n_dist)
    out = (lwr3.exp() * torch.special.gammainc(cr3, rr3 * zr3.unsqueeze(-1))).sum(-1)
    assert out.shape == zr3.shape
