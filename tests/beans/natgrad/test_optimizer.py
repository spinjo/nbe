import torch
from torch.nn import Parameter

from beans.natgrad import (
    AssembledSVDSolver,
    NaturalGradientOptimizer,
)

from .conftest import make_const_case


def _target(case, shift=0.1):
    """A fixed (detached) target slightly off the current particle output."""
    with torch.no_grad():
        return case["particle"].density(case["condition"], case["y"]) + shift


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


def test_state_dict_round_trips_lr():
    """load_state_dict restores lr on a freshly built optimizer over the same particles."""
    c0 = make_const_case(Na=4, seed=0)
    c1 = make_const_case(Na=5, seed=1)
    opt = NaturalGradientOptimizer([c0["particle"], c1["particle"]], lr=0.7)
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
    """Frozen line-search weights accept an overshooting step that the fresh w_fn(g)=1/g rejects."""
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
    """A diag_shifts entry replaces the damping for that particle's solve only, then is restored."""
    ca, cb, cc = make_const_case(seed=3), make_const_case(seed=3), make_const_case(seed=3)
    ft = _target(ca, shift=0.5)
    heavy = 0.8  # strong enough that damped and undamped steps differ measurably

    def step(case, solver, override=None):
        opt = NaturalGradientOptimizer(
            [case["particle"]], solver=solver, lr=1.0, diag_shifts=[override]
        )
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
    """relinearize factorizes at the particle's damping override, not the configured damping."""
    case = make_const_case(seed=3)
    opt = NaturalGradientOptimizer(
        [case["particle"]], solver=AssembledSVDSolver(diag_shift=0.8), diag_shifts=[0.0]
    )
    weights = torch.ones_like(case["y"].reshape(-1))
    solver = opt.relinearize(0, case["condition"], case["y"], weights)

    rhs = torch.ones_like(solver.rhs)
    got = solver.apply_pinv(rhs)
    solver.refilter(0.0)  # what the particle asked for, applied by hand
    torch.testing.assert_close(got, solver.apply_pinv(rhs))
    assert opt.solver.diag_shift == 0.0  # refilter wrote it; _factorize restores, refilter does not
