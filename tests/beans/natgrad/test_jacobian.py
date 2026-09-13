import pytest
import torch

from beans.natgrad import PerSampleJacobian

from .conftest import (
    functional_forward,
    make_const_case,
    make_const_input_mlp_case,
    make_mlp_case,
    named_theta,
)


def _build_op(case):
    """Mirror the optimizer's _build_op: functional_call closure over the particle."""
    particle = case["particle"]
    args = (case["condition"], case["y"], *particle.natgrad_constants(case["condition"]))
    return PerSampleJacobian(functional_forward(particle), named_theta(particle), args)


def _j_alpha(case):
    """Closed-form d p/d alpha of the toy density via vmap(grad), bypassing the net."""

    def prob_alpha(alpha, y_s):
        k = torch.arange(alpha.shape[-1], dtype=y_s.dtype)
        return torch.exp((alpha * torch.exp(-k * y_s)).sum())

    alpha = case["particle"].net(case["condition"]).detach()
    return torch.func.vmap(torch.func.grad(prob_alpha))(alpha, case["y"])


def test_constant_wrapper_j_equals_j_alpha():
    """One (Na,) param (Np == Na -> identity grad through expand) gives J == J_alpha exactly."""
    case = make_const_case(Na=5, Ns=12)
    J = _build_op(case).J
    assert J.shape == (case["Ns"], case["Na"])  # Np == Na
    torch.testing.assert_close(J, _j_alpha(case), rtol=1e-14, atol=1e-15)


def test_evaluate_tracks_live_theta():
    """evaluate() re-reads the live theta; values and J stay at build, a fresh op sees the add."""
    case = make_const_case(Na=4, Ns=6)
    op = _build_op(case)
    v0, J0 = op.values.clone(), op.J.clone()
    torch.testing.assert_close(op.evaluate(), v0, rtol=1e-14, atol=1e-15)
    with torch.no_grad():
        case["param"].add_(0.1 * torch.ones_like(case["param"]))
    assert not torch.allclose(op.evaluate(), v0)
    torch.testing.assert_close(op.values, v0, rtol=0, atol=0)
    torch.testing.assert_close(op.J, J0, rtol=0, atol=0)
    fresh = _build_op(case)  # a fresh op aliases the live param, so it picks the mutation up
    assert not torch.allclose(fresh.J, J0)
    torch.testing.assert_close(fresh.J, _j_alpha(case), rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize("make_case", [make_mlp_case, make_const_input_mlp_case])
def test_j_matches_jacrev(make_case):
    """J == brute-force autograd Jacobian of the batched map (the chain rule through the net)."""
    case = make_case(Na=4, Ns=9)
    op = _build_op(case)
    particle = case["particle"]
    theta = named_theta(particle)
    fn = functional_forward(particle)

    def F(th):
        return torch.func.vmap(lambda *args_s: fn(th, *args_s))(case["condition"], case["y"])

    jac = torch.func.jacrev(F)(theta)  # pytree of (Ns, *param_shape)
    ref = torch.stack(
        [torch.cat([jac[n][s].reshape(-1) for n in theta]) for s in range(case["Ns"])]
    )
    torch.testing.assert_close(op.J, ref)
