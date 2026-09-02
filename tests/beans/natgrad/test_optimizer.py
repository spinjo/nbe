import pytest
import torch
from torch.nn import Parameter

from beans.natgrad import (
    AssembledSVDSolver,
    GradientSolver,
    NaturalGradientOptimizer,
)


def _target(case, shift=0.1):
    """A fixed (detached) target slightly off the current particle output."""
    with torch.no_grad():
        return case["particle"].density(case["condition"], case["y"]) + shift


# ---- closure protocol -------------------------------------------------------------------------


def test_closure_called_exactly_once(make_const_case):
    case = make_const_case()
    opt = NaturalGradientOptimizer(
        [case["particle"]],
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="line_search",
    )
    ft = _target(case)
    calls = {"n": 0}

    def closure():
        calls["n"] += 1
        return [(case["condition"], case["y"], ft, None)]

    opt.step_batch(closure())
    assert calls["n"] == 1  # line search re-evaluates op.values(), not the closure


# ---- gd == -lr * grad -------------------------------------------------------------------------


def test_grad_equiv(make_const_case):
    case = make_const_case(Na=4, Ns=10)
    particle, param = case["particle"], case["param"]
    condition, y = case["condition"], case["y"]
    target = torch.rand(case["Ns"]) + 0.5

    particle.zero_grad(set_to_none=True)  # reference: plain-autograd grad of 0.5*sum r^2
    r = particle.density(condition, y) - target  # backward through vmap guards the GD baseline too
    (0.5 * (r**2).sum()).backward()
    grad = param.grad.detach().clone()

    lr = 0.05
    opt = NaturalGradientOptimizer([particle], solver=GradientSolver(), lr=lr)
    before = param.detach().clone()
    info = opt.step_batch([(condition, y, target, None)])
    delta = param.detach() - before
    torch.testing.assert_close(delta, -lr * grad)
    # GradientSolver: J^T rhs, no spectrum -> None spectral diagnostics
    assert info["sigma_min"][0] is None and info["rank"][0] is None


# ---- requires_grad filter ----------------------------------------------------------------------


def test_frozen_param_excluded_and_not_stepped(make_const_case):
    """requires_grad=False params are constants: no global-group entry, no J column, never stepped."""
    case = make_const_case(Na=4, Ns=10)
    particle = case["particle"]
    particle.frozen = Parameter(torch.randn(3), requires_grad=False)
    frozen_before = particle.frozen.detach().clone()

    opt = NaturalGradientOptimizer(
        [particle],
        solver=AssembledSVDSolver(),
        step_control="line_search",
    )
    assert len(opt.param_groups[0]["params"]) == 1  # only the live (Na,) param
    assert list(opt._params[0]) == ["net.generator_params"]

    ft = _target(case)
    for _ in range(3):
        opt.step_batch([(case["condition"], case["y"], ft, None)])
    op = opt._build_op(0, case["condition"], case["y"])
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


# ---- step control: norm constraint ------------------------------------------------------------


def test_norm_constraint_caps_applied_metric_norm(make_const_case):
    """Over budget: the applied step satisfies ||J.dtheta||^2 <= C and the cap is reported active."""
    case = make_const_case()
    C = 1e-4
    opt = NaturalGradientOptimizer(
        [case["particle"]],
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="norm_constraint",
        norm_constraint_C=C,
    )
    ft = _target(case, shift=1.0)  # large residual -> raw GN step over budget
    with torch.no_grad():
        J = opt._build_op(0, case["condition"], case["y"]).assemble()  # _DirectParams: J == J_alpha
    before = case["param"].detach().clone()
    info = opt.step_batch([(case["condition"], case["y"], ft, None)])
    dtheta = case["param"].detach() - before
    assert float(((J @ dtheta) ** 2).sum()) <= C * (1 + 1e-9)
    assert info["cap_active"][0] is True and info["cap_scale"][0] < 1.0
    # the reported norm describes the step actually applied, so a bound cap reports exactly C
    assert info["metric_norm_sq"][0] == pytest.approx(C, rel=1e-9)


def test_norm_constraint_realizes_the_trust_region_at_lr_below_one(make_const_case):
    """lr scales the step ONCE. The cap and lr are folded into a single alpha, so the realized
    budget is min(lr, sqrt(C/||.||))^2 * ||.||^2 <= C -- not lr^2*C, which is what capping the
    direction and then multiplying by lr again would give."""
    case = make_const_case()
    C, lr = 1e-4, 0.25
    opt = NaturalGradientOptimizer(
        [case["particle"]],
        solver=AssembledSVDSolver(),
        lr=lr,
        step_control="norm_constraint",
        norm_constraint_C=C,
    )
    ft = _target(case, shift=1.0)
    with torch.no_grad():
        J = opt._build_op(0, case["condition"], case["y"]).assemble()
    before = case["param"].detach().clone()
    info = opt.step_batch([(case["condition"], case["y"], ft, None)])
    applied = float(((J @ (case["param"].detach() - before)) ** 2).sum())
    assert applied <= C * (1 + 1e-9)
    assert applied == pytest.approx(info["metric_norm_sq"][0], rel=1e-9)
    assert info["step_scale"][0] == pytest.approx(info["cap_scale"][0], rel=0, abs=0)


# ---- fresh line-search weights (w_fn) ----------------------------------------------------------


def test_batch_item_without_w_fn_matches_shorter_tuple(make_const_case):
    """A 6-element item (condition, y, target, weights, moments, w_fn) with all optional slots None is
    bit-identical to the plain 4-element item -- adding the optional slots (moments=None, w_fn=None)
    must not change behavior on its own."""
    ca, cb = make_const_case(seed=3), make_const_case(seed=3)
    ft = _target(ca)
    opt_a = NaturalGradientOptimizer(
        [ca["particle"]],
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="line_search",
    )
    opt_b = NaturalGradientOptimizer(
        [cb["particle"]],
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="line_search",
    )
    opt_a.step_batch([(ca["condition"], ca["y"], ft, None)])
    opt_b.step_batch([(cb["condition"], cb["y"], ft, None, None, None)])
    torch.testing.assert_close(ca["param"].detach(), cb["param"].detach())


def test_fresh_line_search_rejects_overshoot_frozen_accepts(make_const_case):
    """Frozen (static) line-search weights accept an overshooting GN step that the fresh
    self-consistent weight w_fn(g)=1/g correctly rejects (1/g blows up as g->0)."""
    ca, cb = make_const_case(Na=1, Ns=1, scale=0.0), make_const_case(Na=1, Ns=1, scale=0.0)
    target = torch.tensor([-1000.0])
    weights = torch.ones(1)

    def w_fn(vals):
        return 1.0 / vals.clamp(min=1e-12)

    opt_frozen = NaturalGradientOptimizer(
        [ca["particle"]],
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="line_search",
        max_backtracks=40,
    )
    info_frozen = opt_frozen.step_batch([(ca["condition"], ca["y"], target, weights)])

    opt_fresh = NaturalGradientOptimizer(
        [cb["particle"]],
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="line_search",
        max_backtracks=40,
    )
    info_fresh = opt_fresh.step_batch([(cb["condition"], cb["y"], target, weights, None, w_fn)])

    assert info_frozen["step_scale"][0] == 1.0  # frozen: accepts the raw overshooting step
    assert info_fresh["step_scale"][0] == 0.0  # fresh: correctly rejects it at every scale
    torch.testing.assert_close(cb["param"].detach(), torch.zeros(1))


def test_norm_constraint_inactive_matches_plain_step(make_const_case):
    ca, cb = make_const_case(seed=2), make_const_case(seed=2)
    ft = _target(ca, shift=1e-4)  # tiny residual -> well under budget
    nc = NaturalGradientOptimizer(
        [ca["particle"]],
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="norm_constraint",
        norm_constraint_C=1.0,
    )
    plain = NaturalGradientOptimizer(
        [cb["particle"]],
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="none",
    )
    info = nc.step_batch([(ca["condition"], ca["y"], ft, None)])
    plain.step_batch([(cb["condition"], cb["y"], ft, None)])
    assert info["cap_scale"][0] == 1.0 and info["cap_active"][0] is False
    torch.testing.assert_close(ca["param"].detach(), cb["param"].detach())


# ---- per-particle diag_shift override ---------------------------------------------------------


def test_per_particle_diag_shift_override(make_const_case):
    """particle.solver_diag_shift replaces the configured damping for that particle's solve only,
    and the configured value survives for the next particle."""
    ca, cb, cc = make_const_case(seed=3), make_const_case(seed=3), make_const_case(seed=3)
    ft = _target(ca, shift=0.5)
    heavy = 0.8  # strong enough that damped and undamped steps differ measurably

    def step(case, solver, override=None):
        if override is not None:
            case["particle"].solver_diag_shift = override
        opt = NaturalGradientOptimizer(
            [case["particle"]], solver=solver, lr=1.0, step_control="none"
        )
        before = case["param"].detach().clone()
        opt.step_batch([(case["condition"], case["y"], ft, None)])
        return case["param"].detach() - before, opt.solver

    d_damped, _ = step(ca, AssembledSVDSolver(diag_shift=heavy))
    d_ref, _ = step(cb, AssembledSVDSolver())
    d_over, solver = step(cc, AssembledSVDSolver(diag_shift=heavy), override=None or 0.0)
    torch.testing.assert_close(d_over, d_ref)
    assert not torch.allclose(d_over, d_damped)
    assert solver.diag_shift == heavy  # restored for the next particle's factorize


def test_per_particle_diag_shift_survives_a_relinearize(make_const_case):
    """`relinearize` re-factorizes, so it has to re-apply the override the way `_direction` does.

    It did not. Nothing broke, because the only particle that declares a `solver_diag_shift` today
    is the EM node and it sets `supports_pins = False`, so the pin solve never relinearizes it --
    but the moment a PINNED particle declares one, its first Newton iteration would run in its own
    damping and every later one in the configured damping instead."""
    case = make_const_case(seed=3)
    heavy = 0.8
    case["particle"].solver_diag_shift = 0.0
    opt = NaturalGradientOptimizer(
        [case["particle"]], solver=AssembledSVDSolver(diag_shift=heavy), lr=1.0, step_control="none"
    )
    weights = torch.ones_like(case["y"].reshape(-1))
    solver = opt.relinearize(0, case["condition"], case["y"], weights)

    rhs = torch.ones_like(solver.rhs)
    got = solver.apply_pinv(rhs)
    solver.refilter(0.0)  # what the particle asked for, applied by hand
    torch.testing.assert_close(got, solver.apply_pinv(rhs))
    assert (
        opt.solver.diag_shift == 0.0
    )  # refilter above wrote it; _damp_for restores, refilter does not
