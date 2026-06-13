import pytest
import torch
from torch.nn import Parameter

from beans.natgrad import AssembledSVDSolver, NaturalGradientOptimizer


def _toy_density(alpha, y):  # alpha (Na,) or (Ns, Na), y (Ns,) -> (Ns,): the ToyParticle density
    k = torch.arange(alpha.shape[-1], dtype=y.dtype)
    return torch.exp((alpha * torch.exp(-k * y[:, None])).sum(-1))


def _target(case, shift=0.1):
    """A fixed (detached) target slightly off the current particle output."""
    with torch.no_grad():
        return case["particle"].density(case["rho"], case["y"]) + shift


def _final_loss(case, ft):
    return 0.5 * ((case["particle"].density(case["rho"], case["y"]) - ft) ** 2).sum().item()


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


# ---- multi-particle ---------------------------------------------------------------------------


def test_multiparticle_independent_converges(make_const_case):
    c0 = make_const_case(Na=4, Ns=10, seed=0)
    c1 = make_const_case(Na=5, Ns=12, seed=3)
    g = torch.Generator().manual_seed(99)
    teach0 = 0.2 * torch.randn(c0["Na"], generator=g)
    teach1 = 0.2 * torch.randn(c1["Na"], generator=g)
    ft0 = _toy_density(teach0, c0["y"]).detach()  # exactly realizable targets
    ft1 = _toy_density(teach1, c1["y"]).detach()

    opt = NaturalGradientOptimizer(
        [c0["particle"], c1["particle"]],
        direction="gauss_newton",
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="line_search",
    )

    def closure():
        return [(c0["rho"], c0["y"], ft0, None), (c1["rho"], c1["y"], ft1, None)]

    for _ in range(25):
        info = opt.step(closure)

    assert all(len(info[k]) == 2 for k in info)  # struct-of-arrays, one entry per particle
    assert _final_loss(c0, ft0) < 1e-8 and _final_loss(c1, ft1) < 1e-8


def test_default_gram_solver_converges(make_const_case):
    """The default solver (GramEighSolver) drives loss to the floor through the real PerSampleJacobian.assemble() path"""
    case = make_const_case(Na=4, Ns=12, seed=7)
    g = torch.Generator().manual_seed(5)
    teach = 0.2 * torch.randn(case["Na"], generator=g)
    ft = _toy_density(teach, case["y"]).detach()

    opt = NaturalGradientOptimizer(
        [case["particle"]], direction="gauss_newton", lr=1.0, step_control="line_search"
    )  # default = gram
    assert type(opt.solver).__name__ == "GramEighSolver"
    for _ in range(25):
        info = opt.step(lambda: [(case["rho"], case["y"], ft, None)])
    assert _final_loss(case, ft) < 1e-8
    assert (
        info["rank"][0] is not None and info["sigma_min"][0] is not None
    )  # solver diagnostics set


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


# ---- momentum (SPRING) ------------------------------------------------------------------------


def test_momentum_mu_zero_matches_memoryless(make_const_case):
    """mu=0 reproduces the memoryless update exactly, step by step."""
    ca, cb = make_const_case(seed=3), make_const_case(seed=3)
    ft = _target(ca, shift=0.1)
    mom = NaturalGradientOptimizer(
        [ca["particle"]],
        direction="gauss_newton",
        solver=AssembledSVDSolver(),
        lr=0.5,
        step_control="none",
        use_momentum=True,
        momentum_mu=0.0,
    )
    plain = NaturalGradientOptimizer(
        [cb["particle"]],
        direction="gauss_newton",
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
    """Warm start: phi survives a state_dict round-trip, so the next step matches a twin."""
    ca, cb = make_const_case(seed=4), make_const_case(seed=4)
    ft = _target(ca, shift=0.2)

    def make(case):
        return NaturalGradientOptimizer(
            [case["particle"]],
            direction="gauss_newton",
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
        [case["particle"]],
        direction="gauss_newton",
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
        ft2 = case["particle"].density(rho2, y2) + 0.1
    info = opt.step(lambda: [(rho2, y2, ft2, None)])
    assert info["mu"][0] == 0.0


def test_state_dict_roundtrip_prime_sr(make_const_case):
    ca, cb = make_const_case(seed=5), make_const_case(seed=5)
    ft = _target(ca, shift=0.2)

    def make(case):
        return NaturalGradientOptimizer(
            [case["particle"]],
            direction="gauss_newton",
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
