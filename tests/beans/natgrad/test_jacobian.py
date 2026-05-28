import pytest
import torch

from beans.natgrad import FunctionSpaceJacobian


def _build_op(case, get_flat_funcs):
    params, flatten, unflatten = get_flat_funcs(case["model"])
    params_per_sample = case["model"](case["rho"])
    p_hat, J_alpha = case["head"].prob_and_jac_alpha(params_per_sample, case["y"])
    op = FunctionSpaceJacobian(case["model"], params, case["rho"], J_alpha, flatten, unflatten)
    return op, J_alpha, p_hat


def test_constant_wrapper_assemble_equals_j_alpha(make_const_case, get_flat_funcs):
    """One (Na,) param (Np==Na -> identity VJP) and rho=(Ns,0) give assemble() == J_alpha exactly."""
    case = make_const_case(Na=5, Ns=12)
    op, J_alpha, _ = _build_op(case, get_flat_funcs)

    J = op.assemble()
    assert J.shape == (case["Ns"], case["Na"])           # Np == Na
    torch.testing.assert_close(J, J_alpha, rtol=0, atol=0)   # bit-exact: identity network VJP


def test_constant_wrapper_aliases_live_param(make_const_case, get_flat_funcs):
    """In-place add_ on the live param is seen by the wrapper (the optimizer mutates what prepare() reads)"""
    case = make_const_case(Na=4, Ns=6)
    param = case["param"]
    before = _build_op(case, get_flat_funcs)[0].assemble().clone()
    with torch.no_grad():
        param.add_(torch.ones_like(param))
    op2, J_alpha2, _ = _build_op(case, get_flat_funcs)
    after = op2.assemble()
    assert not torch.allclose(before, after)
    torch.testing.assert_close(after, J_alpha2, rtol=0, atol=0)


def _get_case(name, request, **kwargs):
    """Resolve a case-factory fixture by name (parametrize-friendly indirection)."""
    return request.getfixturevalue(name)(**kwargs)


@pytest.mark.parametrize("case_name", ["make_const_case", "make_mlp_case",
                                       "make_const_input_mlp_case"])
def test_adjoint_identity(case_name, request, get_flat_funcs):
    """<J v, u> == <v, J^T u> across the three case factories (one adjoint check per Jtheta shape)"""
    case = _get_case(case_name, request, Na=4, Ns=7)
    op, _, _ = _build_op(case, get_flat_funcs)
    params, _, _ = get_flat_funcs(case["model"])
    v = {n: torch.randn_like(p) for n, p in params.items()}
    u = torch.randn(case["Ns"])
    lhs = (op.matvec(v) * u).sum()
    rmv = op.rmatvec(u)
    rhs = sum((v[n] * rmv[n]).sum() for n in v)
    torch.testing.assert_close(lhs, rhs)


@pytest.mark.parametrize("case_name", ["make_mlp_case", "make_const_input_mlp_case"])
def test_assemble_matches_jacrev(case_name, request, get_flat_funcs):
    """Factored assemble() == brute-force autograd Jacobian of F(theta)=head.prob(model(rho),y) (J_alpha @ Jtheta)"""
    case = _get_case(case_name, request, Na=4, Ns=9)
    op, _, _ = _build_op(case, get_flat_funcs)
    params, flatten, _ = get_flat_funcs(case["model"])

    def F(p):
        alpha = torch.func.functional_call(case["model"], p, (case["rho"],))   # (Ns, Na)
        return case["head"].prob(alpha, case["y"])                             # (Ns,)

    jac = torch.func.jacrev(F)(params)                   # pytree of (Ns, *param_shape)
    ref = torch.stack([flatten({n: jac[n][s] for n in jac}) for s in range(case["Ns"])])
    torch.testing.assert_close(op.assemble(), ref)
