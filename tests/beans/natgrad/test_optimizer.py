"""NaturalGradientOptimizer: the line search and per-particle damping."""

import torch

from beans.natgrad import AssembledSVDSolver, NaturalGradientOptimizer

from .conftest import make_const_case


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

    assert info_frozen["step_scale"][0] == 1.0
    assert info_fresh["step_scale"][0] == 0.0
    torch.testing.assert_close(cb["param"].detach(), torch.zeros(1))


def test_per_particle_diag_shift_override():
    """A diag_shifts entry replaces the damping in step_batch and relinearize, for that particle."""
    heavy = 0.8  # strong enough that damped and undamped steps differ measurably
    cases = [make_const_case(seed=3) for _ in range(3)]
    with torch.no_grad():
        ft = cases[0]["particle"].density(cases[0]["condition"], cases[0]["y"]) + 0.5
    weights = torch.ones_like(ft)

    def opt(case, diag_shift, override=None):
        solver = AssembledSVDSolver(diag_shift=diag_shift)
        return NaturalGradientOptimizer([case["particle"]], solver=solver, diag_shifts=[override])

    def step(case, *args):
        before = case["param"].detach().clone()
        o = opt(case, *args)
        o.step_batch([(case["condition"], case["y"], ft, None)])
        return case["param"].detach() - before, o.solver

    def pinv(case, *args):
        return opt(case, *args).relinearize(0, case["condition"], case["y"], weights).apply_pinv

    rhs = torch.ones_like(ft)
    torch.testing.assert_close(pinv(cases[0], heavy, 0.0)(rhs), pinv(cases[1], 0.0)(rhs))
    d_damped, _ = step(cases[0], heavy)
    d_ref, _ = step(cases[1], 0.0)
    d_over, solver = step(cases[2], heavy, 0.0)
    torch.testing.assert_close(d_over, d_ref)
    assert not torch.allclose(d_over, d_damped)
    assert solver.diag_shift == heavy
