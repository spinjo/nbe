import pytest
import torch
from torch.nn import Parameter

from beans.natgrad import (
    AssembledSVDSolver,
    GramEighSolver,
    NaiveEighSolver,
    NaturalGradientOptimizer,
)
from beans.natgrad.optimizer import _PrimeSR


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


def test_set_inner_step_switches_to_line_search_and_drops_momentum(make_const_case):
    """Phase switch (e.g. pretrain PRIME-SR -> march line_search): step_control/lr update and the
    accumulated momentum history is dropped, so the next step matches a fresh line_search twin."""
    ca, cb = make_const_case(seed=7), make_const_case(seed=7)
    ft = _target(ca, shift=0.2)
    mom = NaturalGradientOptimizer(
        [ca["particle"]],
        direction="gauss_newton",
        solver=AssembledSVDSolver(),
        lr=0.2,
        step_control="none",
        use_momentum=True,
        momentum_mode="prime_sr",
    )
    mom.step(lambda: [(ca["rho"], ca["y"], ft, None)])  # build phi/prime_sr state
    assert mom._phi[0] is not None and mom._prime_sr._U_prev[0] is not None

    mom.set_inner_step(step_control="line_search", use_momentum=False, lr=1.0)
    assert mom.step_control == "line_search" and not mom.use_momentum
    assert mom.lr == 1.0
    assert mom._phi[0] is None and mom._prime_sr._U_prev[0] is None  # history dropped

    plain = NaturalGradientOptimizer(
        [cb["particle"]],
        direction="gauss_newton",
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="line_search",
    )
    cb["param"].data.copy_(ca["param"].data)  # match params before the compared step
    mom.step(lambda: [(ca["rho"], ca["y"], ft, None)])
    plain.step(lambda: [(cb["rho"], cb["y"], ft, None)])
    torch.testing.assert_close(ca["param"].detach(), cb["param"].detach())


def test_set_inner_step_rejects_bad_step_control(make_const_case):
    opt = NaturalGradientOptimizer([make_const_case()["particle"]], step_control="line_search")
    with pytest.raises(ValueError):
        opt.set_inner_step(step_control="bogus", use_momentum=False)


def test_set_inner_step_builds_prime_sr_for_stepping(make_const_case):
    """Reverse switch (line_search pretrain -> PRIME-SR stepping): an optimizer built WITHOUT momentum
    can be handed prime_sr momentum for the stepping loop, and the machinery is (re)built on demand."""
    ca = make_const_case(seed=3)
    ft = _target(ca, shift=0.2)
    opt = NaturalGradientOptimizer(
        [ca["particle"]],
        direction="gauss_newton",
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="line_search",
    )
    assert opt._prime_sr is None
    opt.set_inner_step(step_control="none", use_momentum=True, lr=0.1, momentum_mode="prime_sr")
    assert opt.use_momentum and opt.step_control == "none" and opt.lr == 0.1
    assert opt._prime_sr is not None
    opt.step(lambda: [(ca["rho"], ca["y"], ft, None)])  # exercises the PRIME-SR path
    assert opt._prime_sr._U_prev[0] is not None


def test_set_inner_step_prime_sr_mu_max(make_const_case):
    """prime_sr_mu_max caps the adaptive mu (a Picard fixed-point solve drives beta -> sqrt(m), so an
    uncapped mu -> 0.999); the cap survives a later set_inner_step that omits it."""
    ca = make_const_case(seed=3)
    ft = _target(ca, shift=0.2)
    opt = NaturalGradientOptimizer(
        [ca["particle"]],
        direction="gauss_newton",
        solver=NaiveEighSolver(),
        lr=1.0,
        step_control="line_search",
    )
    opt.set_inner_step(
        step_control="none",
        use_momentum=True,
        lr=0.5,
        momentum_mode="prime_sr",
        prime_sr_mu_max=0.6,
    )
    assert opt._prime_sr.mu_max == 0.6
    for _ in range(4):  # converging fit: subspace stabilizes -> uncapped mu would exceed 0.6
        info = opt.step(lambda: [(ca["rho"], ca["y"], ft, None)])
        assert info["mu"][0] <= 0.6
    opt.set_inner_step(step_control="none", use_momentum=True, momentum_mode="prime_sr")
    assert opt._prime_sr.mu_max == 0.6  # omitted -> preserved, not silently reset to the default


def test_set_inner_step_rejects_momentum_with_line_search(make_const_case):
    opt = NaturalGradientOptimizer([make_const_case()["particle"]], step_control="none")
    with pytest.raises(ValueError, match="line_search"):
        opt.set_inner_step(step_control="line_search", use_momentum=True)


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


def test_prime_sr_mu_bounded_np_space(make_const_case):
    """PRIME-SR on the production NaiveEighSolver: mu bounded, alpha/rank sane, U_prev lives in the
    Np (parameter) space, and -- unlike the old Ns-kernel version -- a CHANGED BATCH SIZE does NOT
    reset momentum (native_dim = Np is fixed)."""
    case = make_const_case(Na=4, Ns=10)  # Np = 4 params, Ns = 10 samples
    Np = 4
    opt = NaturalGradientOptimizer(
        [case["particle"]],
        direction="gauss_newton",
        solver=NaiveEighSolver(),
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
    assert opt._prime_sr._U_prev[0].shape[0] == Np  # leading vectors are parameter-space now

    # changed batch size: native_dim (Np) is unchanged -> momentum persists (beta computed, no reset)
    Ns2 = case["Ns"] + 3
    y2 = torch.linspace(0.2, 2.0, Ns2)
    rho2 = torch.empty(Ns2, 0)
    with torch.no_grad():
        ft2 = case["particle"].density(rho2, y2) + 0.1
    info = opt.step(lambda: [(rho2, y2, ft2, None)])
    assert info["prime_beta"][0] is not None and 0.0 <= info["mu"][0] <= 0.999
    assert opt._prime_sr._U_prev[0].shape[0] == Np


def test_prime_sr_resets_on_native_dim_change():
    """The reset guard fires only when the NATIVE dimension itself changes (e.g. params frozen), not on
    a batch-size change. Driven directly via a mock solver exposing spectrum_and_vectors()."""

    class _MockSolver:
        def __init__(self, dim):
            self.dim = dim

        def spectrum_and_vectors(self):
            # a well-conditioned descending spectrum + an orthonormal eigenbasis of size `dim`
            s2 = torch.linspace(1.0, 0.1, self.dim)
            U = torch.linalg.qr(torch.randn(self.dim, self.dim))[0]
            return s2, U

    torch.manual_seed(0)
    ps = _PrimeSR(1)
    mu0, d0 = ps.mu(0, _MockSolver(4))
    assert mu0 == 0.0 and d0["beta"] is None  # first call: no history
    mu1, d1 = ps.mu(0, _MockSolver(4))  # same native_dim -> beta computed, no reset
    assert d1["beta"] is not None
    mu2, d2 = ps.mu(0, _MockSolver(5))  # native_dim changed -> reset to mu=0
    assert mu2 == 0.0 and d2["beta"] is None


def test_prime_sr_uses_no_kernel_eigh(make_const_case, monkeypatch):
    """With the naive (Np) solver PRIME-SR must NOT touch the O(Ns^3) kernel_eigh path."""
    case = make_const_case(Na=4, Ns=12)
    solver = NaiveEighSolver()

    def _boom(*a, **k):
        raise AssertionError("kernel_eigh (Ns x Ns) must not be called by Np-space PRIME-SR")

    monkeypatch.setattr(solver, "kernel_eigh", _boom)
    opt = NaturalGradientOptimizer(
        [case["particle"]],
        direction="gauss_newton",
        solver=solver,
        lr=0.5,
        step_control="none",
        use_momentum=True,
        momentum_mode="prime_sr",
    )
    ft = _target(case)
    for _ in range(3):
        opt.step(lambda: [(case["rho"], case["y"], ft, None)])  # would raise if kernel_eigh ran


def test_prime_sr_spectrum_invariant_across_spaces(make_const_case):
    """alpha and rank are spectrum-only -> identical whether PRIME-SR reads the Np (naive) or Ns (gram)
    space, since the nonzero spectra of J^T J and J J^T coincide."""
    diags = {}
    for name, solver in (("naive", NaiveEighSolver()), ("gram", GramEighSolver())):
        case = make_const_case(Na=4, Ns=10, seed=1)
        opt = NaturalGradientOptimizer(
            [case["particle"]],
            direction="gauss_newton",
            solver=solver,
            lr=0.5,
            step_control="none",
            use_momentum=True,
            momentum_mode="prime_sr",
        )
        ft = _target(case)
        opt.step(lambda case=case, ft=ft: [(case["rho"], case["y"], ft, None)])
        info = opt.step(lambda case=case, ft=ft: [(case["rho"], case["y"], ft, None)])
        diags[name] = (info["prime_alpha"][0], info["prime_rank"][0])
    assert diags["naive"][0] == pytest.approx(diags["gram"][0], rel=1e-9)  # alpha matches
    assert diags["naive"][1] == diags["gram"][1]  # rank matches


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
    assert opt._prime_sr._U_prev[0].shape[0] == 4  # U_prev is now Np-shaped (Na=4 params)

    info = opt.step(lambda: [(ca["rho"], ca["y"], ft, None)])
    info2 = opt2.step(lambda: [(cb["rho"], cb["y"], ft, None)])
    assert info2["mu"][0] == info["mu"][0]
    torch.testing.assert_close(cb["param"].detach(), ca["param"].detach())
