"""NaturalGradientOptimizer: the line search and the influence rows."""

import torch

from beans.natgrad import AssembledSVDSolver, NaturalGradientOptimizer

from .conftest import make_const_case


def _overshoot_case(seed=5):
    """A target far above the toy density: the full Gauss-Newton step of exp(linear) overshoots."""
    case = make_const_case(Na=4, Ns=8, seed=seed)
    with torch.no_grad():
        case["target"] = 30.0 * case["particle"].density(case["condition"], case["y"])
    return case


def _step(case):
    opt = NaturalGradientOptimizer(
        [case["particle"]], solver=AssembledSVDSolver(diag_shift=1e-8), lr=1.0
    )
    item = (case["condition"], case["y"], case["target"], torch.ones_like(case["target"]))
    return opt, opt.step_batch([item])


def test_an_overshoot_is_answered_by_a_shorter_step():
    _, info = _step(_overshoot_case())
    assert 0.0 < info["step_scale"][0] < 1.0 and info["rejects"][0] >= 1


def test_the_influence_is_the_applied_steps_first_order_row_weights():
    """read . J (theta_new - theta) == influence . (target - values) for the step the line search
    applied (here shortened), J the particle's autograd Jacobian at the old theta; fit_residual
    is target - values less J of the full direction."""
    case = _overshoot_case()
    p, cond, y = case["particle"], case["condition"], case["y"]
    torch.manual_seed(1)
    read = torch.randn(y.numel())
    weights = 0.5 + torch.rand(y.numel())
    theta = case["param"].detach().clone()

    def density(t):
        def one(c, yy):
            return torch.func.functional_call(p, {"net.generator_params": t}, (c, yy))

        return torch.func.vmap(one)(cond, y)

    J = torch.func.jacrev(density)(theta)
    g = p.density(cond, y).detach()
    opt = NaturalGradientOptimizer([p], solver=AssembledSVDSolver(diag_shift=1e-3), lr=1.0)
    info = opt.step_batch([(cond, y, case["target"], weights, None, None, read)])
    assert 0.0 < info["step_scale"][0] < 1.0
    full = (case["param"].detach() - theta) / info["step_scale"][0]
    torch.testing.assert_close(case["target"] - g - J @ full, info["fit_residual"][0])
    moved = read @ (J @ (case["param"].detach() - theta))
    torch.testing.assert_close(
        moved, info["influence"][0] @ (case["target"] - g), rtol=1e-9, atol=0
    )
