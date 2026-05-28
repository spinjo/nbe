import torch

from beans.natgrad import AssembledSVDSolver, NaturalGradientOptimizer


def _target(case, shift=0.1):
    """A fixed (detached) target slightly off the current head output."""
    with torch.no_grad():
        return case["head"].prob(case["model"](case["rho"]), case["y"]) + shift


# ---- closure contract -------------------------------------------------------------------------

def test_closure_called_exactly_once(make_const_case):
    case = make_const_case()
    opt = NaturalGradientOptimizer([case["model"]], [case["head"]], method="factored",
                                   solver=AssembledSVDSolver(), lr=1.0, line_search="backtracking")
    ft = _target(case)
    calls = {"n": 0}

    def closure():
        calls["n"] += 1
        return [(case["rho"], case["y"], ft, None)]

    opt.step(closure)
    assert calls["n"] == 1                               # line search re-runs loss(), not the closure


# ---- gd == -lr * grad -------------------------------------------------------------------------

def test_grad_equiv(make_const_case):
    case = make_const_case(Na=4, Ns=10)
    model, head, param = case["model"], case["head"], case["param"]
    rho, y = case["rho"], case["y"]
    target = torch.rand(case["Ns"]) + 0.5

    model.zero_grad(set_to_none=True)                    # reference: plain-autograd grad of 0.5*sum r^2
    r = head.prob(model(rho), y) - target
    (0.5 * (r ** 2).sum()).backward()
    grad = param.grad.detach().clone()

    lr = 0.05
    opt = NaturalGradientOptimizer([model], [head], method="gd", lr=lr, line_search=None)
    before = param.detach().clone()
    info = opt.step(lambda: [(rho, y, target, None)])
    delta = param.detach() - before
    torch.testing.assert_close(delta, -lr * grad)
    assert info["sigma_min"][0] is None and info["rank"][0] is None     # gd: no solver diagnostics
    assert info["sigma_alpha_min"][0] is None                           # gated off by default (L9a)


def test_sigma_alpha_min_gated(make_const_case):
    """sigma_alpha_min (extra svdvals(J_alpha)): None by default, finite positive only with track_sigma_alpha=True"""
    case = make_const_case(Na=4, Ns=10)
    ft = _target(case)
    off = NaturalGradientOptimizer([case["model"]], [case["head"]], method="factored",
                                   solver=AssembledSVDSolver())
    assert off.step(lambda: [(case["rho"], case["y"], ft, None)])["sigma_alpha_min"][0] is None

    on = NaturalGradientOptimizer([case["model"]], [case["head"]], method="factored",
                                  solver=AssembledSVDSolver(), track_sigma_alpha=True)
    val = on.step(lambda: [(case["rho"], case["y"], ft, None)])["sigma_alpha_min"][0]
    assert isinstance(val, float) and val > 0


# ---- multi-particle ---------------------------------------------------------------------------

def test_multiparticle_independent_converges(make_const_case):
    c0 = make_const_case(Na=4, Ns=10, seed=0)
    c1 = make_const_case(Na=5, Ns=12, seed=3)
    g = torch.Generator().manual_seed(99)
    teach0 = 0.2 * torch.randn(c0["Na"], generator=g)
    teach1 = 0.2 * torch.randn(c1["Na"], generator=g)
    ft0 = c0["head"].prob(teach0.expand(c0["Ns"], -1), c0["y"]).detach()    # exactly realizable targets
    ft1 = c1["head"].prob(teach1.expand(c1["Ns"], -1), c1["y"]).detach()

    opt = NaturalGradientOptimizer([c0["model"], c1["model"]], [c0["head"], c1["head"]],
                                   method="factored", solver=AssembledSVDSolver(),
                                   lr=1.0, line_search="backtracking")

    def closure():
        return [(c0["rho"], c0["y"], ft0, None), (c1["rho"], c1["y"], ft1, None)]

    for _ in range(25):
        info = opt.step(closure)

    assert all(len(info[k]) == 2 for k in info)          # struct-of-arrays, one entry per particle
    final0 = 0.5 * ((c0["head"].prob(c0["model"](c0["rho"]), c0["y"]) - ft0) ** 2).sum().item()
    final1 = 0.5 * ((c1["head"].prob(c1["model"](c1["rho"]), c1["y"]) - ft1) ** 2).sum().item()
    assert final0 < 1e-8 and final1 < 1e-8


def test_default_gram_solver_converges(make_const_case):
    """The default solver (GramEighSolver) drives loss to the floor through the real FunctionSpaceJacobian.assemble() path"""
    case = make_const_case(Na=4, Ns=12, seed=7)
    g = torch.Generator().manual_seed(5)
    teach = 0.2 * torch.randn(case["Na"], generator=g)
    ft = case["head"].prob(teach.expand(case["Ns"], -1), case["y"]).detach()

    opt = NaturalGradientOptimizer([case["model"]], [case["head"]], method="factored",
                                   lr=1.0, line_search="backtracking")          # default = gram
    assert type(opt.solver).__name__ == "GramEighSolver"
    for _ in range(25):
        info = opt.step(lambda: [(case["rho"], case["y"], ft, None)])
    final = 0.5 * ((case["head"].prob(case["model"](case["rho"]), case["y"]) - ft) ** 2).sum().item()
    assert final < 1e-8
    assert info["rank"][0] is not None and info["sigma_min"][0] is not None      # solver diagnostics set


# ---- torch.optim contract ---------------------------------------------------------------------

def test_one_global_param_group_and_state_dict(make_const_case):
    c0 = make_const_case(Na=4, seed=0)
    c1 = make_const_case(Na=5, seed=1)
    opt = NaturalGradientOptimizer([c0["model"], c1["model"]], [c0["head"], c1["head"]], lr=0.7)
    assert len(opt.param_groups) == 1                    # one global group
    assert len(opt.param_groups[0]["params"]) == 2       # one (Na,) param per particle
    assert opt.lr == 0.7

    sd = opt.state_dict()
    opt2 = NaturalGradientOptimizer([c0["model"], c1["model"]], [c0["head"], c1["head"]], lr=0.01)
    opt2.load_state_dict(sd)
    assert opt2.lr == 0.7 and opt2.param_groups[0]["lr"] == 0.7   # lr round-trips via the group
