import torch

from beans.natgrad import NaturalGradientOptimizer


def _natgrad(case, lr=1.0):
    return NaturalGradientOptimizer([case["model"]], [case["head"]], lr=lr)


def _step_once(opt, case):
    """One real optimizer step -- so scheduler.step() follows optimizer.step() (the training order)."""
    target = torch.rand(case["Ns"]) + 0.5
    opt.step(lambda: [(case["rho"], case["y"], target, None)])


def test_cosine_anneals(make_const_case):
    """CosineAnnealingLR anneals the lr the optimizer reads (param_groups[0]['lr'])."""
    case = make_const_case()
    opt = _natgrad(case)
    lr0 = opt.param_groups[0]["lr"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=0.0)
    _step_once(opt, case)
    for _ in range(5):
        sched.step()
    assert opt.param_groups[0]["lr"] < lr0


def test_plateau_reduces_on_stall(make_const_case):
    """ReduceLROnPlateau cuts the lr after `patience` non-improving val losses."""
    case = make_const_case()
    opt = _natgrad(case)
    lr0 = opt.param_groups[0]["lr"]
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min",
                                                       factor=0.5, patience=2)
    _step_once(opt, case)
    sched.step(1.0)                                  # first val sets the best
    for _ in range(4):                               # stalled: no improvement -> reduce after patience
        sched.step(1.0)
    assert opt.param_groups[0]["lr"] < lr0
