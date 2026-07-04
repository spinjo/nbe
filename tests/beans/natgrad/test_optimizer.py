import pytest
import torch
from torch.nn import Parameter

from beans.natgrad import (
    AssembledSVDSolver,
    NaturalGradientOptimizer,
)


def _target(case, shift=0.1):
    """A fixed (detached) target slightly off the current particle output."""
    with torch.no_grad():
        return case["particle"].density(case["rho"], case["y"]) + shift


# ---- closure protocol -------------------------------------------------------------------------


def test_closure_called_exactly_once(make_const_case):
    case = make_const_case()
    opt = NaturalGradientOptimizer(
        [case["particle"]],
        direction="gauss_newton",
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="line_search",
    )
    ft = _target(case)
    calls = {"n": 0}

    def closure():
        calls["n"] += 1
        return [(case["rho"], case["y"], ft, None)]

    opt.step(closure)
    assert calls["n"] == 1  # line search re-evaluates op.values(), not the closure


# ---- gd == -lr * grad -------------------------------------------------------------------------


def test_grad_equiv(make_const_case):
    case = make_const_case(Na=4, Ns=10)
    particle, param = case["particle"], case["param"]
    rho, y = case["rho"], case["y"]
    target = torch.rand(case["Ns"]) + 0.5

    particle.zero_grad(set_to_none=True)  # reference: plain-autograd grad of 0.5*sum r^2
    r = particle.density(rho, y) - target  # backward through vmap guards the GD baseline too
    (0.5 * (r**2).sum()).backward()
    grad = param.grad.detach().clone()

    lr = 0.05
    opt = NaturalGradientOptimizer([particle], direction="gradient", lr=lr)
    before = param.detach().clone()
    info = opt.step(lambda: [(rho, y, target, None)])
    delta = param.detach() - before
    torch.testing.assert_close(delta, -lr * grad)
    assert info["sigma_min"][0] is None and info["rank"][0] is None  # gd: no solver diagnostics


# ---- requires_grad filter ----------------------------------------------------------------------


def test_frozen_param_excluded_and_not_stepped(make_const_case):
    """requires_grad=False params are constants: no global-group entry, no J column, never stepped."""
    case = make_const_case(Na=4, Ns=10)
    particle = case["particle"]
    particle.frozen = Parameter(torch.randn(3), requires_grad=False)
    frozen_before = particle.frozen.detach().clone()

    opt = NaturalGradientOptimizer(
        [particle],
        direction="gauss_newton",
        solver=AssembledSVDSolver(),
        step_control="line_search",
    )
    assert len(opt.param_groups[0]["params"]) == 1  # only the live (Na,) param
    assert list(opt._params[0]) == ["net.generator_params"]

    ft = _target(case)
    for _ in range(3):
        opt.step(lambda: [(case["rho"], case["y"], ft, None)])
    op = opt._build_op(0, case["rho"], case["y"])
    assert op.assemble().shape == (case["Ns"], case["Na"])  # Np == Na: no frozen column
    torch.testing.assert_close(particle.frozen.detach(), frozen_before, rtol=0, atol=0)


# ---- torch.optim API --------------------------------------------------------------------------


def test_one_global_param_group_and_state_dict(make_const_case):
    c0 = make_const_case(Na=4, seed=0)
    c1 = make_const_case(Na=5, seed=1)
    opt = NaturalGradientOptimizer([c0["particle"], c1["particle"]], lr=0.7)
    assert len(opt.param_groups) == 1  # one global group
    assert len(opt.param_groups[0]["params"]) == 2  # one (Na,) param per particle
    assert opt.lr == 0.7

    sd = opt.state_dict()
    opt2 = NaturalGradientOptimizer([c0["particle"], c1["particle"]], lr=0.01)
    opt2.load_state_dict(sd)
    assert opt2.lr == 0.7 and opt2.param_groups[0]["lr"] == 0.7  # lr round-trips via the group


# ---- constructor validation -------------------------------------------------------------------


def test_constructor_validation(make_const_case):
    case = make_const_case()
    args = ([case["particle"]],)
    with pytest.raises(ValueError):
        NaturalGradientOptimizer(*args, step_control="bogus")
    with pytest.raises(ValueError):
        NaturalGradientOptimizer(*args, direction="bogus")


# ---- step control: norm constraint ------------------------------------------------------------


def test_norm_constraint_caps_applied_metric_norm(make_const_case):
    """Over budget: the applied step satisfies ||J.dtheta||^2 <= C and the cap is reported active."""
    case = make_const_case()
    C = 1e-4
    opt = NaturalGradientOptimizer(
        [case["particle"]],
        direction="gauss_newton",
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="norm_constraint",
        norm_constraint_C=C,
    )
    ft = _target(case, shift=1.0)  # large residual -> raw GN step over budget
    with torch.no_grad():
        J = opt._build_op(0, case["rho"], case["y"]).assemble()  # _DirectParams: J == J_alpha
    before = case["param"].detach().clone()
    info = opt.step(lambda: [(case["rho"], case["y"], ft, None)])
    dtheta = case["param"].detach() - before
    assert float(((J @ dtheta) ** 2).sum()) <= C * (1 + 1e-9)
    assert info["cap_active"][0] is True and info["scale"][0] < 1.0
    assert info["metric_norm_sq"][0] > C  # reported norm is the pre-cap one


def test_norm_constraint_inactive_matches_plain_step(make_const_case):
    ca, cb = make_const_case(seed=2), make_const_case(seed=2)
    ft = _target(ca, shift=1e-4)  # tiny residual -> well under budget
    nc = NaturalGradientOptimizer(
        [ca["particle"]],
        direction="gauss_newton",
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="norm_constraint",
        norm_constraint_C=1.0,
    )
    plain = NaturalGradientOptimizer(
        [cb["particle"]],
        direction="gauss_newton",
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="none",
    )
    info = nc.step(lambda: [(ca["rho"], ca["y"], ft, None)])
    plain.step(lambda: [(cb["rho"], cb["y"], ft, None)])
    assert info["scale"][0] == 1.0 and info["cap_active"][0] is False
    torch.testing.assert_close(ca["param"].detach(), cb["param"].detach())


# ---- set_inner_step ---------------------------------------------------------------------------


def test_set_inner_step_switches_step_control_and_lr(make_const_case):
    """Phase switch (pretrain -> march): step_control and lr update in place, so the next step matches
    a fresh twin built directly with the new settings."""
    ca, cb = make_const_case(seed=7), make_const_case(seed=7)
    ft = _target(ca, shift=0.2)
    opt = NaturalGradientOptimizer(
        [ca["particle"]],
        direction="gauss_newton",
        solver=AssembledSVDSolver(),
        lr=0.2,
        step_control="none",
    )
    opt.step(lambda: [(ca["rho"], ca["y"], ft, None)])

    opt.set_inner_step(step_control="line_search", lr=1.0)
    assert opt.step_control == "line_search" and opt.lr == 1.0

    plain = NaturalGradientOptimizer(
        [cb["particle"]],
        direction="gauss_newton",
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="line_search",
    )
    cb["param"].data.copy_(ca["param"].data)  # match params before the compared step
    opt.step(lambda: [(ca["rho"], ca["y"], ft, None)])
    plain.step(lambda: [(cb["rho"], cb["y"], ft, None)])
    torch.testing.assert_close(ca["param"].detach(), cb["param"].detach())


def test_set_inner_step_updates_norm_constraint(make_const_case):
    """The stepping loop can be handed a trust-region step + its own budget."""
    opt = NaturalGradientOptimizer(
        [make_const_case()["particle"]], step_control="line_search", norm_constraint_C=1e-3
    )
    opt.set_inner_step(step_control="norm_constraint", lr=0.5, norm_constraint_C=1e-4)
    assert opt.step_control == "norm_constraint" and opt.lr == 0.5
    assert opt.norm_constraint_C == 1e-4


def test_set_inner_step_rejects_bad_step_control(make_const_case):
    opt = NaturalGradientOptimizer([make_const_case()["particle"]], step_control="line_search")
    with pytest.raises(ValueError):
        opt.set_inner_step(step_control="bogus")
