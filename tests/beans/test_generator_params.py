import math

import numpy as np
import pytest
import torch
from scipy.special import gammaln

from beans.generator import (
    GammaMixture,
    RelativeKineticEnergyGenerator,
    align_row_params,
    gamma_log_prob,
)
from beans.quadrature import resolve_use_hermgauss

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1)


def _gamma(n_dist):
    return GammaMixture(n_dist=n_dist, **GEN_KWARGS)


@pytest.mark.parametrize("n_dist", [1, 8, 50])
def test_log_prob_matches_manual_unpack(n_dist):
    """log_prob(params, y) with batched params (B, Na) and one-paramset-many-y matches the hand-
    computed mixture (the _log_prob_comp trailing-axes broadcast)."""
    gm = _gamma(n_dist)
    params = torch.randn(4, gm.num_params)

    y = torch.linspace(0.05, 8.0, 64).unsqueeze(0).expand(4, -1)  # (4, 64)
    lp = gm.log_prob(params, y)

    log_w, conc, rate = gm._unpack_params(params)
    z = y.unsqueeze(-1)
    comp = log_w.unsqueeze(1) + gamma_log_prob(z, conc.unsqueeze(1), rate.unsqueeze(1))
    expected = torch.logsumexp(comp, dim=-1).clamp(min=gm._log_tiny)
    assert lp.shape == (4, 64)
    torch.testing.assert_close(lp, expected)


def test_log_prob_batched_matches_per_sample_vmap():
    """The pure log_prob(params, y) is layout-agnostic: batched (Ns, Na)+(Ns,) equals the per-sample
    (Na,)+scalar form under vmap."""
    gm = _gamma(8)
    Ns = 16
    params_ps = 0.3 * torch.randn(Ns, gm.num_params)
    y = torch.linspace(0.1, 5.0, Ns)

    lp_batched = gm.log_prob(params_ps, y)
    assert lp_batched.shape == (Ns,)

    lp_vmap = torch.func.vmap(gm.log_prob)(params_ps, y)
    torch.testing.assert_close(lp_vmap, lp_batched, rtol=1e-14, atol=0)

    for s in (0, Ns // 2, Ns - 1):
        scalar = gm.log_prob(params_ps[s], y[s])
        assert scalar.shape == ()
        torch.testing.assert_close(scalar, lp_batched[s])


def test_log_prob_vmap_grad_finite_and_matches_fd():
    """grad_and_value+vmap of exp(log_prob) wrt params yields the J_alpha row and matches FD."""
    gm = _gamma(4)  # Na = 12, small for a fast FD sweep
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=1.3)
    Ns, Na = 10, gm.num_params
    params_ps = 0.3 * torch.randn(Ns, Na)
    y = torch.linspace(0.1, 5.0, Ns)
    mass_T = torch.zeros(Ns)

    def f_scalar(p, yy, m):
        return rkeg.log_prob(p, yy, m).exp()

    J_alpha, f_val = torch.func.vmap(torch.func.grad_and_value(f_scalar, argnums=0))(
        params_ps, y, mass_T
    )
    assert J_alpha.shape == (Ns, Na)
    assert torch.isfinite(J_alpha).all()

    eps = 1e-6
    J_fd = torch.zeros(Ns, Na)
    for j in range(Na):
        dp_plus = params_ps.clone()
        dp_plus[:, j] += eps
        dp_minus = params_ps.clone()
        dp_minus[:, j] -= eps
        f_plus = torch.func.vmap(f_scalar)(dp_plus, y, mass_T)
        f_minus = torch.func.vmap(f_scalar)(dp_minus, y, mass_T)
        J_fd[:, j] = (f_plus - f_minus) / (2 * eps)
    torch.testing.assert_close(J_alpha, J_fd, atol=1e-5, rtol=1e-4)


def test_rkeg_massless_cancellation():
    """At mass_T=0 the RKEG transform reduces to gm.log_prob(y/T) - log T."""
    gm = _gamma(8)
    T = 1.5
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=T)
    params = torch.randn(gm.num_params)

    Ns = 50
    y = torch.linspace(0.05, 8.0, Ns)
    lhs = rkeg.log_prob(params, y, torch.zeros(()))
    rhs = gm.log_prob(params, y / T) - math.log(T)
    torch.testing.assert_close(lhs, rhs)


@pytest.mark.parametrize("mass_T_val", [0.0, 0.7])
def test_rkeg_log_prob_batched_matches_vmap(mass_T_val):
    """RKEG.log_prob with explicit params and mass_T: batched equals per-sample under vmap, at
    mass_T zero and non-zero alike."""
    gm = _gamma(8)
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=1.3)
    Ns = 16
    params = torch.randn(Ns, gm.num_params)
    y = torch.linspace(0.05, 6.0, Ns)
    mass_T = torch.full((Ns,), mass_T_val)

    lp = rkeg.log_prob(params, y, mass_T)
    assert lp.shape == (Ns,)

    lp_vmap = torch.func.vmap(rkeg.log_prob)(params, y, mass_T)
    torch.testing.assert_close(lp_vmap, lp, rtol=0, atol=0)


def test_rkeg_log_prob_grad_finite():
    """vmap(grad) of exp(log_prob) wrt params is finite (the natgrad J row primitive)."""
    gm = _gamma(4)
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=1.3)
    Ns, Na = 10, gm.num_params
    params_ps = 0.3 * torch.randn(Ns, Na)
    y = torch.linspace(0.1, 5.0, Ns)
    mass_T = torch.zeros(Ns)

    def prob(p, yy, m):
        return rkeg.log_prob(p, yy, m).exp()

    J, p_hat = torch.func.vmap(torch.func.grad_and_value(prob, argnums=0))(params_ps, y, mass_T)
    assert J.shape == (Ns, Na)
    assert torch.isfinite(J).all() and torch.isfinite(p_hat).all()


def test_sample_is_deterministic_given_params():
    """sample(params, n) is a pure function of params + RNG: same params + seed -> same draws."""
    gm = _gamma(8)
    params = torch.randn(4, gm.num_params)
    nsamples = 100

    torch.manual_seed(0)
    y0 = gm.sample(params, nsamples)
    torch.manual_seed(0)
    y1 = gm.sample(params, nsamples)
    assert y0.shape == (4, nsamples)
    assert (y0 > 0).all()
    torch.testing.assert_close(y0, y1, rtol=0, atol=0)


@pytest.mark.parametrize("power", [1, 2.5, 7])
def test_power_moment_matches_the_closed_form(power):
    """power_moment(params, k) == sum_d w_d Gamma(c_d+k)/(Gamma(c_d) r_d^k), against an independent
    scipy evaluation (re-running power_moment itself cannot fail for any implementation of it)."""
    gm = _gamma(8)
    params = torch.randn(4, gm.num_params)

    log_w, conc, rate = (t.double().numpy() for t in gm._unpack_params(params))
    expected = (np.exp(log_w + gammaln(conc + power) - gammaln(conc)) * rate**-power).sum(-1)
    torch.testing.assert_close(
        gm.power_moment(params, power).double(), torch.from_numpy(expected), rtol=1e-12, atol=0
    )


def test_general_moment_batched_matches_per_sample_vmap():
    """general_moment(params, g) batched (B, Na) equals per-sample (Na,) under vmap (the trailing-
    axes general_moment layout)."""
    torch.manual_seed(0)
    gm = _gamma(6)
    params = 0.3 * torch.randn(3, gm.num_params)

    def g_func(y):
        return y**2 + torch.exp(-y)

    ref = gm.general_moment(params, g_func, use_hermgauss=False)
    out = torch.func.vmap(lambda p: gm.general_moment(p, g_func, use_hermgauss=False))(params)
    torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("mass_T_val", [0.0, 0.7])
def test_rkeg_general_moment_batched_matches_vmap(mass_T_val):
    """RKEG.general_moment: batched equals per-sample under vmap (explicit mass_T)."""
    torch.manual_seed(0)
    gm = _gamma(6)
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=1.3)
    params = 0.3 * torch.randn(2, gm.num_params)
    mass_T = torch.full((2, 1), mass_T_val)

    def g_func(y):
        return torch.log1p(y)

    ref = rkeg.general_moment(params, g_func, mass_T, use_hermgauss=False)
    out = torch.func.vmap(lambda p, m: rkeg.general_moment(p, g_func, m, use_hermgauss=False))(
        params, mass_T.squeeze(-1)
    )
    torch.testing.assert_close(out, ref)


def test_general_moment_use_hermgauss_tensor_selects_per_element():
    """A per-batch-element bool mask picks Laguerre or Hermite independently per row, and the
    moment equals each row's single-rule moment (the compute-both-then-where mechanism)."""
    torch.manual_seed(0)
    gm = _gamma(6)
    params = 0.3 * torch.randn(4, gm.num_params)

    def g_func(y):
        return y.clamp(min=gm.z_min).sqrt()  # sqrt(zeta) branch -> the rule actually matters

    lag = gm.general_moment(params, g_func, use_hermgauss=False)
    herm = gm.general_moment(params, g_func, use_hermgauss=True)
    assert (lag - herm).abs().max() > 1e-6  # the two rules genuinely differ on this integrand

    mask = torch.tensor([False, True, True, False])
    mixed = gm.general_moment(params, g_func, use_hermgauss=mask)
    expected = torch.where(mask, herm, lag)
    torch.testing.assert_close(mixed, expected, rtol=0, atol=0)


def test_rkeg_general_moment_mask_is_per_batch_row():
    """A per-row mask (what the caller resolves from mass_T vs mT_crit) routes each row through
    RKEG to the rule a static generator of that mass would use."""
    torch.manual_seed(0)
    gm = GammaMixture(n_dist=6, quadrature="adaptive", mT_crit=1.0, **GEN_KWARGS)
    T = 1.3
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=T)

    params = 0.3 * torch.randn(2, gm.num_params)
    mass_T = torch.tensor([0.1, 5.0])  # below / above mT_crit -> laguerre / hermite
    mask = resolve_use_hermgauss(gm.quadrature, mass_T=mass_T, mT_crit=gm.mT_crit)

    def g_func(y):
        return y.clamp(min=1e-30).sqrt()

    out = rkeg.general_moment(params, g_func, mass_T, use_hermgauss=mask)
    exp0 = rkeg.general_moment(params[:1], g_func, mass_T[:1], use_hermgauss=False)
    exp1 = rkeg.general_moment(params[1:], g_func, mass_T[1:], use_hermgauss=True)
    torch.testing.assert_close(out[:1], exp0, rtol=0, atol=0)
    torch.testing.assert_close(out[1:], exp1, rtol=0, atol=0)

    # (B, 1) is the shape production actually passes; the mask must still be per batch row, not
    # broadcast into a (B, B) moment
    out2d = rkeg.general_moment(params, g_func, mass_T.reshape(-1, 1), use_hermgauss=mask)
    assert out2d.shape == out.shape
    torch.testing.assert_close(out2d, out, rtol=0, atol=0)


@pytest.mark.parametrize("use_hermgauss", [False, True])
def test_rkeg_general_moment_grad_finite(use_hermgauss):
    """vmap(grad) through the quadrature (the fermion-norm tape) is finite."""
    torch.manual_seed(0)
    gm = _gamma(4)
    rkeg = RelativeKineticEnergyGenerator(gm, temperature=1.0)
    params = 0.3 * torch.randn(3, gm.num_params)
    mass_T = torch.tensor([0.0, 0.5, 1.0])

    def moment(p, m):
        return rkeg.general_moment(p, lambda y: 1 / (1 + y**2), m, use_hermgauss)

    grads = torch.func.vmap(torch.func.grad(moment))(params, mass_T)
    assert grads.shape == params.shape
    assert grads.isfinite().all()
    assert grads.abs().sum() > 0


def test_align_row_params_padding_preserves_the_mixture_sum():
    """align_row_params only pads axes that broadcast away, so the mixture sum is unchanged."""
    torch.manual_seed(30)
    n_dist = 6
    lw = torch.log_softmax(torch.randn(n_dist, dtype=torch.float64), -1)
    conc = torch.rand(n_dist, dtype=torch.float64) + 1
    rate = torch.rand(n_dist, dtype=torch.float64) + 0.5
    z1 = torch.rand(20, dtype=torch.float64)
    lw2, c2, r2 = align_row_params(lw, conc, rate, z1)
    ref_direct = (lw.exp() * torch.special.gammainc(conc, rate * z1.unsqueeze(-1))).sum(-1)
    ref_padded = (lw2.exp() * torch.special.gammainc(c2, r2 * z1.unsqueeze(-1))).sum(-1)
    torch.testing.assert_close(ref_padded, ref_direct, rtol=0, atol=0)

    R = 4
    lwr = torch.log_softmax(torch.randn(R, n_dist, dtype=torch.float64), -1)
    concr = torch.rand(R, n_dist, dtype=torch.float64) + 1
    rater = torch.rand(R, n_dist, dtype=torch.float64) + 0.5
    zr1 = torch.rand(R, dtype=torch.float64)
    lwr2, _, _ = align_row_params(lwr, concr, rater, zr1)
    assert torch.equal(lwr2, lwr)  # no-op: n_extras=0 (batch_rank=1, ref.ndim=1)

    zr3 = torch.rand(R, 9, 16, dtype=torch.float64)
    lwr3, cr3, rr3 = align_row_params(lwr, concr, rater, zr3)
    assert lwr3.shape == (R, 1, 1, n_dist)
    # broadcasts correctly against zr3.unsqueeze(-1)
    out = (lwr3.exp() * torch.special.gammainc(cr3, rr3 * zr3.unsqueeze(-1))).sum(-1)
    assert out.shape == zr3.shape
