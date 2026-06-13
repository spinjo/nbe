import pytest
import torch

from beans.natgrad import PerSampleJacobian


def _build_op(case, get_flat_funcs):
    """Mirror the optimizer's _build_op: functional_call closure over the particle."""
    particle = case["particle"]
    theta, flatten, unflatten = get_flat_funcs(particle)
    args = (case["rho"], case["y"], *particle.natgrad_constants(case["rho"]))

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    return PerSampleJacobian(fn, theta, args, flatten, unflatten)


def _j_alpha(case):
    """Closed-form d p/d alpha of the toy density via vmap(grad), bypassing the net."""

    def prob_alpha(alpha, y_s):
        k = torch.arange(alpha.shape[-1], dtype=y_s.dtype)
        return torch.exp((alpha * torch.exp(-k * y_s)).sum())

    alpha = case["particle"].net(case["rho"]).detach()
    return torch.func.vmap(torch.func.grad(prob_alpha))(alpha, case["y"])


def test_constant_wrapper_assemble_equals_j_alpha(make_const_case, get_flat_funcs):
    """One (Na,) param (Np==Na -> identity grad through expand) gives assemble() == J_alpha exactly."""
    case = make_const_case(Na=5, Ns=12)
    op = _build_op(case, get_flat_funcs)

    J = op.assemble()
    assert J.shape == (case["Ns"], case["Na"])  # Np == Na
    torch.testing.assert_close(J, _j_alpha(case), rtol=0, atol=0)


def test_constant_wrapper_aliases_live_param(make_const_case, get_flat_funcs):
    """In-place add_ on the live param is seen by a fresh op (the optimizer mutates what prepare() reads)"""
    case = make_const_case(Na=4, Ns=6)
    param = case["param"]
    before = _build_op(case, get_flat_funcs).assemble().clone()
    with torch.no_grad():
        param.add_(torch.ones_like(param))
    after = _build_op(case, get_flat_funcs).assemble()
    assert not torch.allclose(before, after)
    torch.testing.assert_close(after, _j_alpha(case), rtol=0, atol=0)


def test_values_track_live_theta(make_const_case, get_flat_funcs):
    """values() re-evaluates at the live theta (what the line search needs); value_and_jac is cached."""
    case = make_const_case(Na=4, Ns=6)
    op = _build_op(case, get_flat_funcs)
    v0, J0 = op.value_and_jac()
    torch.testing.assert_close(op.values(), v0, rtol=0, atol=0)
    with torch.no_grad():
        case["param"].add_(0.1 * torch.ones_like(case["param"]))
    assert not torch.allclose(op.values(), v0)
    assert op.value_and_jac()[1] is J0  # cache: consumed before theta writes in the step


def _get_case(name, request, **kwargs):
    """Resolve a case-factory fixture by name (parametrize-friendly indirection)."""
    return request.getfixturevalue(name)(**kwargs)


@pytest.mark.parametrize(
    "case_name", ["make_const_case", "make_mlp_case", "make_const_input_mlp_case"]
)
def test_adjoint_identity(case_name, request, get_flat_funcs):
    """<J v, u> == <v, J^T u> across the three case factories (one adjoint check per Jtheta shape)"""
    case = _get_case(case_name, request, Na=4, Ns=7)
    op = _build_op(case, get_flat_funcs)
    theta, _, _ = get_flat_funcs(case["particle"])
    v = {n: torch.randn_like(p) for n, p in theta.items()}
    u = torch.randn(case["Ns"])
    lhs = (op.matvec(v) * u).sum()
    rmv = op.rmatvec(u)
    rhs = sum((v[n] * rmv[n]).sum() for n in v)
    torch.testing.assert_close(lhs, rhs)


@pytest.mark.parametrize("case_name", ["make_mlp_case", "make_const_input_mlp_case"])
def test_assemble_matches_jacrev(case_name, request, get_flat_funcs):
    """assemble() == brute-force autograd Jacobian of the batched map (the chain rule through the net)"""
    case = _get_case(case_name, request, Na=4, Ns=9)
    op = _build_op(case, get_flat_funcs)
    particle = case["particle"]
    theta, flatten, _ = get_flat_funcs(particle)

    def F(th):
        def one(rho_s, y_s):
            return torch.func.functional_call(particle, th, (rho_s, y_s))

        return torch.func.vmap(one)(case["rho"], case["y"])

    jac = torch.func.jacrev(F)(theta)  # pytree of (Ns, *param_shape)
    ref = torch.stack([flatten({n: jac[n][s] for n in jac}) for s in range(case["Ns"])])
    torch.testing.assert_close(op.assemble(), ref)
