import pytest
import torch

from beans.natgrad import AssembledSVDSolver, NaturalGradientOptimizer


def _target(case, shift=0.1):
    """A fixed (detached) target slightly off the current head output."""
    with torch.no_grad():
        return case["head"].prob(case["model"](case["rho"]), case["y"]) + shift


# ---- closure contract -------------------------------------------------------------------------


def test_closure_called_exactly_once(make_const_case):
    case = make_const_case()
    opt = NaturalGradientOptimizer(
        [case["model"]],
        [case["head"]],
        method="factored",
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
    assert calls["n"] == 1  # line search re-runs loss(), not the closure


# ---- gd == -lr * grad -------------------------------------------------------------------------


def test_grad_equiv(make_const_case):
    case = make_const_case(Na=4, Ns=10)
    model, head, param = case["model"], case["head"], case["param"]
    rho, y = case["rho"], case["y"]
    target = torch.rand(case["Ns"]) + 0.5

    model.zero_grad(set_to_none=True)  # reference: plain-autograd grad of 0.5*sum r^2
    r = head.prob(model(rho), y) - target
    (0.5 * (r**2).sum()).backward()
    grad = param.grad.detach().clone()

    lr = 0.05
    opt = NaturalGradientOptimizer([model], [head], method="gd", lr=lr)
    before = param.detach().clone()
    info = opt.step(lambda: [(rho, y, target, None)])
    delta = param.detach() - before
    torch.testing.assert_close(delta, -lr * grad)
    assert info["sigma_min"][0] is None and info["rank"][0] is None  # gd: no solver diagnostics
    assert info["sigma_alpha_min"][0] is None  # gated off by default (L9a)


def test_sigma_alpha_min_gated(make_const_case):
    """sigma_alpha_min (extra svdvals(J_alpha)): None by default, finite positive only with track_sigma_alpha=True"""
    case = make_const_case(Na=4, Ns=10)
    ft = _target(case)
    off = NaturalGradientOptimizer(
        [case["model"]], [case["head"]], method="factored", solver=AssembledSVDSolver()
    )
    assert off.step(lambda: [(case["rho"], case["y"], ft, None)])["sigma_alpha_min"][0] is None

    on = NaturalGradientOptimizer(
        [case["model"]],
        [case["head"]],
        method="factored",
        solver=AssembledSVDSolver(),
        track_sigma_alpha=True,
    )
    val = on.step(lambda: [(case["rho"], case["y"], ft, None)])["sigma_alpha_min"][0]
    assert isinstance(val, float) and val > 0


# ---- multi-particle ---------------------------------------------------------------------------


def test_multiparticle_independent_converges(make_const_case):
    c0 = make_const_case(Na=4, Ns=10, seed=0)
    c1 = make_const_case(Na=5, Ns=12, seed=3)
    g = torch.Generator().manual_seed(99)
    teach0 = 0.2 * torch.randn(c0["Na"], generator=g)
    teach1 = 0.2 * torch.randn(c1["Na"], generator=g)
    ft0 = (
        c0["head"].prob(teach0.expand(c0["Ns"], -1), c0["y"]).detach()
    )  # exactly realizable targets
    ft1 = c1["head"].prob(teach1.expand(c1["Ns"], -1), c1["y"]).detach()

    opt = NaturalGradientOptimizer(
        [c0["model"], c1["model"]],
        [c0["head"], c1["head"]],
        method="factored",
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="line_search",
    )

    def closure():
        return [(c0["rho"], c0["y"], ft0, None), (c1["rho"], c1["y"], ft1, None)]

    for _ in range(25):
        info = opt.step(closure)

    assert all(len(info[k]) == 2 for k in info)  # struct-of-arrays, one entry per particle
    final0 = 0.5 * ((c0["head"].prob(c0["model"](c0["rho"]), c0["y"]) - ft0) ** 2).sum().item()
    final1 = 0.5 * ((c1["head"].prob(c1["model"](c1["rho"]), c1["y"]) - ft1) ** 2).sum().item()
    assert final0 < 1e-8 and final1 < 1e-8


def test_default_gram_solver_converges(make_const_case):
    """The default solver (GramEighSolver) drives loss to the floor through the real FunctionSpaceJacobian.assemble() path"""
    case = make_const_case(Na=4, Ns=12, seed=7)
    g = torch.Generator().manual_seed(5)
    teach = 0.2 * torch.randn(case["Na"], generator=g)
    ft = case["head"].prob(teach.expand(case["Ns"], -1), case["y"]).detach()

    opt = NaturalGradientOptimizer(
        [case["model"]], [case["head"]], method="factored", lr=1.0, step_control="line_search"
    )  # default = gram
    assert type(opt.solver).__name__ == "GramEighSolver"
    for _ in range(25):
        info = opt.step(lambda: [(case["rho"], case["y"], ft, None)])
    final = (
        0.5 * ((case["head"].prob(case["model"](case["rho"]), case["y"]) - ft) ** 2).sum().item()
    )
    assert final < 1e-8
    assert (
        info["rank"][0] is not None and info["sigma_min"][0] is not None
    )  # solver diagnostics set


# ---- torch.optim contract ---------------------------------------------------------------------


def test_one_global_param_group_and_state_dict(make_const_case):
    c0 = make_const_case(Na=4, seed=0)
    c1 = make_const_case(Na=5, seed=1)
    opt = NaturalGradientOptimizer([c0["model"], c1["model"]], [c0["head"], c1["head"]], lr=0.7)
    assert len(opt.param_groups) == 1  # one global group
    assert len(opt.param_groups[0]["params"]) == 2  # one (Na,) param per particle
    assert opt.lr == 0.7

    sd = opt.state_dict()
    opt2 = NaturalGradientOptimizer([c0["model"], c1["model"]], [c0["head"], c1["head"]], lr=0.01)
    opt2.load_state_dict(sd)
    assert opt2.lr == 0.7 and opt2.param_groups[0]["lr"] == 0.7  # lr round-trips via the group


# ---- constructor validation -------------------------------------------------------------------


def test_constructor_validation(make_const_case):
    case = make_const_case()
    args = ([case["model"]], [case["head"]])
    with pytest.raises(ValueError):
        NaturalGradientOptimizer(*args, step_control="bogus")
    with pytest.raises(ValueError):  # SPRING assumes a fixed step
        NaturalGradientOptimizer(*args, step_control="line_search", use_momentum=True)
    with pytest.raises(ValueError):  # mu=1 diverges along ker S
        NaturalGradientOptimizer(*args, use_momentum=True, momentum_mu=1.0)
    with pytest.raises(ValueError):
        NaturalGradientOptimizer(*args, use_momentum=True, momentum_mode="bogus")


# ---- step control: norm constraint ------------------------------------------------------------


def test_norm_constraint_caps_applied_metric_norm(make_const_case):
    """Over budget: the applied step satisfies ||J.dtheta||^2 <= C and the cap is reported active."""
    case = make_const_case()
    C = 1e-4
    opt = NaturalGradientOptimizer(
        [case["model"]],
        [case["head"]],
        method="factored",
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="norm_constraint",
        norm_constraint_C=C,
    )
    ft = _target(case, shift=1.0)  # large residual -> raw GN step over budget
    with torch.no_grad():
        _, J_alpha = case["head"].prob_and_jac_alpha(case["model"](case["rho"]), case["y"])
    before = case["param"].detach().clone()
    info = opt.step(lambda: [(case["rho"], case["y"], ft, None)])
    dtheta = case["param"].detach() - before  # _DirectParams: Jtheta = I, so J = J_alpha
    assert float(((J_alpha @ dtheta) ** 2).sum()) <= C * (1 + 1e-9)
    assert info["cap_active"][0] is True and info["scale"][0] < 1.0
    assert info["metric_norm_sq"][0] > C  # reported norm is the pre-cap one


def test_norm_constraint_inactive_matches_plain_step(make_const_case):
    ca, cb = make_const_case(seed=2), make_const_case(seed=2)
    ft = _target(ca, shift=1e-4)  # tiny residual -> well under budget
    nc = NaturalGradientOptimizer(
        [ca["model"]],
        [ca["head"]],
        method="factored",
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="norm_constraint",
        norm_constraint_C=1.0,
    )
    plain = NaturalGradientOptimizer(
        [cb["model"]],
        [cb["head"]],
        method="factored",
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="none",
    )
    info = nc.step(lambda: [(ca["rho"], ca["y"], ft, None)])
    plain.step(lambda: [(cb["rho"], cb["y"], ft, None)])
    assert info["scale"][0] == 1.0 and info["cap_active"][0] is False
    torch.testing.assert_close(ca["param"].detach(), cb["param"].detach())


# ---- momentum (SPRING) ------------------------------------------------------------------------


def test_momentum_mu_zero_matches_memoryless(make_const_case):
    """mu=0 reproduces the memoryless update exactly, step by step."""
    ca, cb = make_const_case(seed=3), make_const_case(seed=3)
    ft = _target(ca, shift=0.1)
    mom = NaturalGradientOptimizer(
        [ca["model"]],
        [ca["head"]],
        method="factored",
        solver=AssembledSVDSolver(),
        lr=0.5,
        step_control="none",
        use_momentum=True,
        momentum_mu=0.0,
    )
    plain = NaturalGradientOptimizer(
        [cb["model"]],
        [cb["head"]],
        method="factored",
        solver=AssembledSVDSolver(),
        lr=0.5,
        step_control="none",
    )
    for _ in range(3):
        info = mom.step(lambda: [(ca["rho"], ca["y"], ft, None)])
        plain.step(lambda: [(cb["rho"], cb["y"], ft, None)])
        torch.testing.assert_close(ca["param"].detach(), cb["param"].detach())
    assert info["mu"][0] == 0.0


def test_state_dict_roundtrip_preserves_phi(make_const_case):
    """Warm-start contract: phi survives a state_dict round-trip, so the next step matches a twin."""
    ca, cb = make_const_case(seed=4), make_const_case(seed=4)
    ft = _target(ca, shift=0.2)

    def make(case):
        return NaturalGradientOptimizer(
            [case["model"]],
            [case["head"]],
            method="factored",
            solver=AssembledSVDSolver(),
            lr=0.5,
            step_control="none",
            use_momentum=True,
            momentum_mu=0.9,
        )

    opt = make(ca)
    opt.step(lambda: [(ca["rho"], ca["y"], ft, None)])  # builds phi
    sd = opt.state_dict()
    assert "natgrad_phi" in sd

    cb["param"].data.copy_(ca["param"].data)  # optimizer state carries no param values
    opt2 = make(cb)
    opt2.load_state_dict(sd)
    torch.testing.assert_close(opt2._phi[0], opt._phi[0])

    opt.step(lambda: [(ca["rho"], ca["y"], ft, None)])
    opt2.step(lambda: [(cb["rho"], cb["y"], ft, None)])
    torch.testing.assert_close(cb["param"].detach(), ca["param"].detach())


# ---- PRIME-SR ---------------------------------------------------------------------------------


def test_prime_sr_mu_bounded_and_resets(make_const_case):
    case = make_const_case(Na=4, Ns=10)
    opt = NaturalGradientOptimizer(
        [case["model"]],
        [case["head"]],
        method="factored",
        solver=AssembledSVDSolver(),
        lr=0.5,
        step_control="none",
        use_momentum=True,
        momentum_mode="prime_sr",
    )
    ft = _target(case)
    info = opt.step(lambda: [(case["rho"], case["y"], ft, None)])
    assert info["mu"][0] == 0.0 and info["prime_beta"][0] is None  # no history on the first step
    for _ in range(3):
        info = opt.step(lambda: [(case["rho"], case["y"], ft, None)])
        assert 0.0 <= info["mu"][0] <= 0.999
        assert info["prime_alpha"][0] >= 1.0 and info["prime_rank"][0] >= 1

    Ns2 = case["Ns"] + 3  # changed batch size: U_prev lives in R^Ns,
    y2 = torch.linspace(0.2, 2.0, Ns2)  # incomparable across sample spaces -> mu=0
    rho2 = torch.empty(Ns2, 0)
    with torch.no_grad():
        ft2 = case["head"].prob(case["model"](rho2), y2) + 0.1
    info = opt.step(lambda: [(rho2, y2, ft2, None)])
    assert info["mu"][0] == 0.0


def test_state_dict_roundtrip_prime_sr(make_const_case):
    ca, cb = make_const_case(seed=5), make_const_case(seed=5)
    ft = _target(ca, shift=0.2)

    def make(case):
        return NaturalGradientOptimizer(
            [case["model"]],
            [case["head"]],
            method="factored",
            solver=AssembledSVDSolver(),
            lr=0.5,
            step_control="none",
            use_momentum=True,
            momentum_mode="prime_sr",
        )

    opt = make(ca)
    for _ in range(2):  # populate phi and the PRIME-SR history
        opt.step(lambda: [(ca["rho"], ca["y"], ft, None)])
    sd = opt.state_dict()
    assert "natgrad_phi" in sd and "natgrad_prime_sr" in sd

    cb["param"].data.copy_(ca["param"].data)
    opt2 = make(cb)
    opt2.load_state_dict(sd)
    assert opt2._prime_sr._m_prev == opt._prime_sr._m_prev
    torch.testing.assert_close(opt2._prime_sr._U_prev[0], opt._prime_sr._U_prev[0])

    info = opt.step(lambda: [(ca["rho"], ca["y"], ft, None)])
    info2 = opt2.step(lambda: [(cb["rho"], cb["y"], ft, None)])
    assert info2["mu"][0] == info["mu"][0]
    torch.testing.assert_close(cb["param"].detach(), ca["param"].detach())
