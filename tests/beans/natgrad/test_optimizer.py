import torch
from torch.nn import Parameter

from beans.natgrad import (
    AssembledSVDSolver,
    GradientSolver,
    NaturalGradientOptimizer,
)

from .conftest import make_const_case


def _target(case, shift=0.1):
    """A fixed (detached) target slightly off the current particle output."""
    with torch.no_grad():
        return case["particle"].density(case["condition"], case["y"]) + shift


def test_grad_equiv():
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


def test_frozen_param_excluded_and_not_stepped():
    """requires_grad=False params are constants: no group entry, no J column, never stepped."""
    case = make_const_case(Na=4, Ns=10)
    particle = case["particle"]
    particle.frozen = Parameter(torch.randn(3), requires_grad=False)
    frozen_before = particle.frozen.detach().clone()

    opt = NaturalGradientOptimizer([particle], solver=AssembledSVDSolver())
    assert len(opt.param_groups[0]["params"]) == 1  # only the live (Na,) param
    assert list(opt._params[0]) == ["net.generator_params"]

    ft = _target(case)
    for _ in range(3):
        opt.step_batch([(case["condition"], case["y"], ft, None)])
    op = opt._build_op(0, case["condition"], case["y"])
    assert op.J.shape == (case["Ns"], case["Na"])  # Np == Na: no frozen column
    torch.testing.assert_close(particle.frozen.detach(), frozen_before, rtol=0, atol=0)


def test_one_global_param_group_and_state_dict():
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


def test_batch_item_without_w_fn_matches_shorter_tuple():
    """A 6-element item with both optional slots None is bit-identical to the 4-element item."""
    ca, cb = make_const_case(seed=3), make_const_case(seed=3)
    ft = _target(ca)
    opt_a = NaturalGradientOptimizer([ca["particle"]], solver=AssembledSVDSolver(), lr=1.0)
    opt_b = NaturalGradientOptimizer([cb["particle"]], solver=AssembledSVDSolver(), lr=1.0)
    opt_a.step_batch([(ca["condition"], ca["y"], ft, None)])
    opt_b.step_batch([(cb["condition"], cb["y"], ft, None, None, None)])
    torch.testing.assert_close(ca["param"].detach(), cb["param"].detach())


def test_fresh_line_search_rejects_overshoot_frozen_accepts():
    """Frozen (static) line-search weights accept an overshooting GN step that the fresh
    self-consistent weight w_fn(g)=1/g correctly rejects (1/g blows up as g->0)."""
    ca, cb = make_const_case(Na=1, Ns=1, scale=0.0), make_const_case(Na=1, Ns=1, scale=0.0)
    target = torch.tensor([-1000.0])
    weights = torch.ones(1)

    def w_fn(vals):
        return 1.0 / vals.clamp(min=1e-12)

    opt_frozen = NaturalGradientOptimizer([ca["particle"]], solver=AssembledSVDSolver(), lr=1.0)
    info_frozen = opt_frozen.step_batch([(ca["condition"], ca["y"], target, weights)])

    opt_fresh = NaturalGradientOptimizer([cb["particle"]], solver=AssembledSVDSolver(), lr=1.0)
    info_fresh = opt_fresh.step_batch([(cb["condition"], cb["y"], target, weights, None, w_fn)])

    assert info_frozen["step_scale"][0] == 1.0  # frozen: accepts the raw overshooting step
    assert info_fresh["step_scale"][0] == 0.0  # fresh: correctly rejects it at every scale
    torch.testing.assert_close(cb["param"].detach(), torch.zeros(1))


def test_per_particle_diag_shift_override():
    """particle.solver_diag_shift replaces the configured damping for that particle's solve only,
    and the configured value survives for the next particle."""
    ca, cb, cc = make_const_case(seed=3), make_const_case(seed=3), make_const_case(seed=3)
    ft = _target(ca, shift=0.5)
    heavy = 0.8  # strong enough that damped and undamped steps differ measurably

    def step(case, solver, override=None):
        if override is not None:
            case["particle"].solver_diag_shift = override
        opt = NaturalGradientOptimizer([case["particle"]], solver=solver, lr=1.0)
        before = case["param"].detach().clone()
        opt.step_batch([(case["condition"], case["y"], ft, None)])
        return case["param"].detach() - before, opt.solver

    d_damped, _ = step(ca, AssembledSVDSolver(diag_shift=heavy))
    d_ref, _ = step(cb, AssembledSVDSolver())
    d_over, solver = step(cc, AssembledSVDSolver(diag_shift=heavy), override=0.0)
    torch.testing.assert_close(d_over, d_ref)
    assert not torch.allclose(d_over, d_damped)
    assert solver.diag_shift == heavy  # restored for the next particle's factorize


def test_per_particle_diag_shift_survives_a_relinearize():
    """relinearize re-factorizes, so it has to re-apply the particle's damping override the way
    _direction does; otherwise a pinned particle's first Newton iteration runs in its own damping
    and every later one in the configured damping."""
    case = make_const_case(seed=3)
    case["particle"].solver_diag_shift = 0.0
    opt = NaturalGradientOptimizer([case["particle"]], solver=AssembledSVDSolver(diag_shift=0.8))
    weights = torch.ones_like(case["y"].reshape(-1))
    solver = opt.relinearize(0, case["condition"], case["y"], weights)

    rhs = torch.ones_like(solver.rhs)
    got = solver.apply_pinv(rhs)
    solver.refilter(0.0)  # what the particle asked for, applied by hand
    torch.testing.assert_close(got, solver.apply_pinv(rhs))
    assert opt.solver.diag_shift == 0.0  # refilter wrote it; _factorize restores, refilter does not
