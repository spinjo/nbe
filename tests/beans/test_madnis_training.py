"""Online MadNIS flow training: FlowScoreJacobian, FlowTrainer (gd/natgrad x
variance/kl), and the bath.py/stepper.py stash+hook wiring.

Kept light (no march / no heavy e2e): tiny flows, small batches, reuses the mock bath/particle helpers
from test_madnis_sampling.py.
"""

import pytest
import torch

from beans.natgrad import FlowScoreJacobian
from beans.natgrad.solvers import GramEighSolver
from tests.beans.test_madnis_sampling import (
    MADNIS_CFG,
    _learned_particle,
    _MadnisMockBath,
)

TRAIN_CFG = dict(
    mode="natgrad",
    lr=1.0,
    train_samples=64,
    line_search=False,
    solver=dict(name="gram", diag_shift=1e-5, rcond=None),
)


def _flow_proc(mode="natgrad", loss="variance", **train_overrides):
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=1.0, is_boson=True)
    p.prepare(
        torch.zeros(1, 0)
    )  # sets p.mass; shape[0]=1 broadcasts against any get_madnis_score batch
    train_cfg = dict(TRAIN_CFG, mode=mode, **train_overrides)
    cfg = dict(MADNIS_CFG, loss=loss, training=train_cfg)
    bath = _MadnisMockBath([p], (0, 0), (0, 0, 0), madnis=cfg)
    bath._ensure_madnis(torch.device("cpu"))
    return bath.process_list[0]


# --------------------------------------------------------------------------- FlowScoreJacobian


def test_flow_score_jacobian_matches_naive_autograd_reference():
    """Decisive check against a plain per-row .backward(gradient=one_hot, retain_graph=True) reference
    through get_madnis_score's NORMAL (grad-enabled) forward path -- exact, not approximate. Finite
    differences are NOT used here: this coupling flow's rational-quadratic splines make even
    single-parameter FD unreliable at eps scales that resolve gradients (confirmed while building this
    test), a known artifact of testing spline-based flows this way, not a bug in the mechanism."""
    proc = _flow_proc()
    torch.manual_seed(0)
    n_train = 5
    v = torch.rand(n_train, proc._madnis_D)

    op = FlowScoreJacobian(proc, v)
    S = op.assemble()

    for p in proc._flow_inv.parameters():
        p.grad = None
    with torch.enable_grad():
        log_g = proc.get_madnis_score(v)
    names = list(proc._flow_inv.global_params.keys())
    offsets, off = [], 0
    for n in names:
        ne = proc._flow_inv.global_params[n].numel()
        offsets.append((n, off, off + ne))
        off += ne
    S_ref = torch.zeros_like(S)
    for i in range(n_train):
        for p in proc._flow_inv.parameters():
            p.grad = None
        one_hot = torch.zeros(n_train)
        one_hot[i] = 1.0
        log_g.backward(gradient=one_hot, retain_graph=True)
        for n, a, b in offsets:
            g = proc._flow_inv.global_params[n].grad
            if g is not None:
                S_ref[i, a:b] = g.reshape(-1)
    torch.testing.assert_close(S, S_ref, rtol=0, atol=0)


def test_flow_score_jacobian_values_matches_get_madnis_score():
    proc = _flow_proc()
    torch.manual_seed(2)
    v = torch.rand(6, proc._madnis_D)
    op = FlowScoreJacobian(proc, v)
    torch.testing.assert_close(op.values(), proc.get_madnis_score(v), rtol=1e-9, atol=1e-9)


# --------------------------------------------------------------------------- FlowTrainer / natgrad


def test_natgrad_step_matches_explicit_gram_solve():
    """The delta FlowTrainer.step applies equals an independently-built GramEighSolver solve on the
    SAME (S, c) -- no line search, so the applied step is exactly lr * delta_flat."""
    proc = _flow_proc(mode="natgrad", loss="kl", line_search=False, lr=1.0)
    torch.manual_seed(3)
    n_train = 20
    v = torch.rand(n_train, proc._madnis_D)
    log_q_bar = proc.get_madnis_score(v).detach()
    hat_w = torch.rand(n_train) + 0.1
    stash = (v, log_q_bar, hat_w)

    op = FlowScoreJacobian(proc, v)
    c = hat_w.abs()
    c_centered = c - c.mean()
    ref_solver = GramEighSolver(rcond=None, diag_shift=1e-5)
    ref_solver.factorize(op, -c_centered, weights=None)
    delta_flat = ref_solver.apply_pinv(ref_solver.rhs)
    delta_ref = op.unflatten(delta_flat)

    gp = proc._flow_inv.global_params
    before = {n: gp[n].detach().clone() for n in delta_ref}
    proc._flow_trainer.step(stash)
    for n in delta_ref:
        torch.testing.assert_close(gp[n].detach(), before[n] + delta_ref[n], rtol=1e-6, atol=1e-8)


def test_natgrad_fixed_point_constant_weight_gives_near_zero_step():
    """hat_w exactly constant across the batch -> c_centered == 0 -> rhs == 0 -> delta == 0 regardless
    of the solver's pseudo-inverse (no-op-in-expectation centering of c)."""
    proc = _flow_proc(mode="natgrad", loss="variance", line_search=False, lr=1.0)
    torch.manual_seed(4)
    v = torch.rand(16, proc._madnis_D)
    log_q_bar = proc.get_madnis_score(v).detach()
    hat_w = torch.full((16,), 2.0)  # abs()**2 constant -> c_centered == 0 exactly
    stash = (v, log_q_bar, hat_w)

    gp = proc._flow_inv.global_params
    before = {n: gp[n].detach().clone() for n in gp}
    proc._flow_trainer.step(stash)
    for n in gp:
        torch.testing.assert_close(gp[n].detach(), before[n], rtol=0, atol=1e-10)


# --------------------------------------------------------------------------- loss decreases


def _true_loss(trainer, proc, v, log_q_bar, hat_w):
    c = hat_w.abs() if trainer.loss_name == "kl" else hat_w.square()
    with torch.no_grad():
        return float(trainer._loss(proc.get_madnis_score(v), c, log_q_bar))


@pytest.mark.parametrize("mode", ["gd", "natgrad"])
@pytest.mark.parametrize("loss", ["variance", "kl"])
def test_loss_decreases_over_training_steps(mode, loss):
    lr = 1e-2 if mode == "gd" else 0.3
    proc = _flow_proc(mode=mode, loss=loss, lr=lr, line_search=(mode == "natgrad"))
    torch.manual_seed(5)
    n_train = 64
    v = torch.rand(n_train, proc._madnis_D)
    log_q_bar = proc.get_madnis_score(v).detach()
    # synthetic peaked target: large weight on samples near the batch's first coordinate ~ 0.5
    hat_w = torch.exp(-20 * (v[:, 0] - 0.5) ** 2).detach() + 0.05

    losses = []
    for _ in range(30):
        losses.append(_true_loss(proc._flow_trainer, proc, v, log_q_bar, hat_w))
        proc._flow_trainer.step((v, log_q_bar, hat_w))
    losses.append(_true_loss(proc._flow_trainer, proc, v, log_q_bar, hat_w))
    assert losses[-1] < losses[0]


# --------------------------------------------------------------------------- alignment / off-path


def test_train_stash_hat_w_matches_integrand_at_stashed_indices():
    """Exact alignment check: independently reconstruct the subsample `idx` (same seed, same
    torch.randint call as sample_phase_space's R6 draw) without reading any of proc's internals, then
    recompute hat_w from `integrand` alone via the production (post-R5) formula and compare exactly.
    This is the property that actually broke in e2e (the narrowed_i_rest_particles bug) -- a
    shape/finiteness-only check would not have caught it."""
    proc = _flow_proc(mode="natgrad", train_samples=32)
    p = proc.particles[0]
    p.prepare(torch.zeros(6, 0))
    y1, _ = p.sample(1)
    proc._rng.manual_seed(123)
    torch.manual_seed(6)
    proc.collision_contribution(48, y1=y1, breakdown=False)

    v_sub, log_q_sub, hat_w = proc._train_stash
    integrand = proc.results["integrand"]
    n_flat = integrand.numel()
    n_train = min(proc._flow_trainer.train_samples, n_flat)
    idx = torch.randint(0, n_flat, (n_train,), generator=torch.Generator().manual_seed(123))

    row_norm = integrand.abs().mean(dim=-1, keepdim=True).expand(integrand.shape).reshape(-1)[idx]
    degenerate = row_norm <= proc.tiny
    expected_hat_w = torch.where(
        degenerate,
        torch.zeros_like(row_norm),
        integrand.reshape(-1)[idx] / row_norm.clamp(min=proc.tiny),
    )
    assert v_sub.shape == (32, proc._madnis_D)
    torch.testing.assert_close(hat_w, expected_hat_w, rtol=0, atol=0)


def test_no_stash_when_training_mode_null():
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=1.0, is_boson=True)
    bath = _MadnisMockBath(
        [p], (0, 0), (0, 0, 0), madnis=MADNIS_CFG
    )  # no training block -> mode null
    bath._ensure_madnis(torch.device("cpu"))
    proc = bath.process_list[0]
    assert proc._flow_trainer is None
    p.prepare(torch.zeros(6, 0))
    y1, _ = p.sample(1)
    proc.collision_contribution(32, y1=y1, breakdown=False)
    assert proc._train_stash is None


def test_training_enabled_does_not_change_this_calls_integrand():
    """Enabling the trainer only records a stash for the NEXT external step -- it must not perturb the
    current collision_contribution call's result (same seed => byte-identical integrand)."""
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(
        mass=1.0, is_boson=True
    )  # ONE particle shared by both baths -> identical sampling
    p.prepare(torch.zeros(6, 0))
    torch.manual_seed(7)
    y1, _ = p.sample(1)

    bath_off = _MadnisMockBath([p], (0, 0), (0, 0, 0), madnis=MADNIS_CFG)
    bath_off._ensure_madnis(torch.device("cpu"))
    bath_on = _MadnisMockBath([p], (0, 0), (0, 0, 0), madnis=dict(MADNIS_CFG, training=TRAIN_CFG))
    bath_on._ensure_madnis(torch.device("cpu"))

    # force identical flow params across the two independently-initialized flows
    with torch.no_grad():
        gp_off = bath_off.process_list[0]._flow_fwd.global_params
        gp_on = bath_on.process_list[0]._flow_fwd.global_params
        for n_off, n_on in zip(sorted(gp_off), sorted(gp_on), strict=True):
            gp_on[n_on].data.copy_(gp_off[n_off].data)

    torch.manual_seed(9)
    bath_off.process_list[0].collision_contribution(32, y1=y1, breakdown=False)
    torch.manual_seed(9)
    bath_on.process_list[0].collision_contribution(32, y1=y1, breakdown=False)
    torch.testing.assert_close(
        bath_off.process_list[0].results["integrand"],
        bath_on.process_list[0].results["integrand"],
        rtol=0,
        atol=0,
    )
    assert bath_on.process_list[0]._train_stash is not None
    assert bath_off.process_list[0]._train_stash is None


def test_det_fwd_inv_roundtrip_survives_a_training_update():
    """fwd/inv share global-param storage (Phase 1 finding) -- confirm an IN-PLACE natgrad update to
    _flow_inv's params is seen by _flow_fwd too: det_fwd(u)*det_inv(fwd(u)) == 1 still holds post-update."""
    proc = _flow_proc(mode="natgrad", loss="variance", line_search=False, lr=0.5)
    torch.manual_seed(10)
    n_train = 24
    v = torch.rand(n_train, proc._madnis_D)
    log_q_bar = proc.get_madnis_score(v).detach()
    hat_w = torch.rand(n_train) + 0.1
    proc._flow_trainer.step((v, log_q_bar, hat_w))

    u = torch.rand(8, proc._madnis_D)
    v_fwd, det_fwd = proc._flow_apply(proc._flow_fwd, u)
    _, det_inv = proc._flow_apply(proc._flow_inv, v_fwd)
    torch.testing.assert_close(det_fwd * det_inv, torch.ones_like(det_fwd), rtol=1e-6, atol=1e-8)
