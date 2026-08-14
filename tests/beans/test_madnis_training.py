"""Online MadNIS flow training: FlowScoreJacobian, FlowTrainer (gd/natgrad x
variance/kl), and the bath.py/stepper.py stash+hook wiring.

Kept light (no march / no heavy e2e): tiny flows, small batches, reuses the mock bath/particle helpers
from test_madnis_sampling.py.
"""

import pytest
import torch
from omegaconf import OmegaConf

from beans.natgrad import FlowScoreJacobian
from beans.natgrad.flow_trainer import FlowTrainer, TrainStash
from beans.natgrad.solvers import (
    AssembledSVDSolver,
    GradientSolver,
    GramEighSolver,
    NaiveEighSolver,
    TruncatedSVDSolver,
)
from tests.beans.test_madnis_sampling import (
    MADNIS_CFG,
    _learned_particle,
    _MadnisMockBath,
)

TRAIN_CFG = dict(
    mode="natgrad",
    lr=1.0,
    train_fraction=0.25,
    init_seed=None,
    march_updates=True,
    line_search=True,
    max_backtracks=5,
    holdout_frac=0.25,
    accept_margin_sem=1.0,
    trust_region_c=1e-2,
    lm=dict(
        enabled=True,
        raise_factor=10.0,
        decay_factor=2.0,
        diag_shift_min=1e-8,
        diag_shift_max=1e-1,
        max_retries=2,
    ),
    solver=dict(name="gram", diag_shift=1e-5, rcond=None, k=None, power_iterations=2),
)

# legacy explicit-solve overrides: no line search (so no LM/holdout) and an inert trust region
LEGACY = dict(line_search=False, lm=dict(enabled=False), trust_region_c=1e30)


def _flow_proc(mode="natgrad", loss="variance", device="cpu", **train_overrides):
    torch.set_default_dtype(torch.float64)
    if device != "cpu":  # conftest restores; the manual driver sets it per run
        torch.set_default_device(device)
    p = _learned_particle(mass=1.0, is_boson=True)
    p.prepare(
        torch.zeros(1, 0)
    )  # sets p.mass; shape[0]=1 broadcasts against any get_madnis_score batch
    train_cfg = OmegaConf.merge(TRAIN_CFG, {"mode": mode, **train_overrides})
    cfg = OmegaConf.merge(MADNIS_CFG, {"loss": loss, "training": train_cfg})
    bath = _MadnisMockBath([p], (0, 0), (0, 0, 0), madnis=cfg)
    bath._ensure_madnis(torch.device(device))
    return bath.process_list[0]


def _cond_rows(proc, n):
    """Condition rows for a hand-made training batch (the mock flows are y1-conditioned like
    production); None once a test forces an unconditional flow."""
    dim = proc._flow_cond.dim
    return 2 * torch.rand(n, dim) - 1 if dim else None


# --------------------------------------------------------------------------- FlowScoreJacobian


def test_flow_score_jacobian_matches_naive_autograd_reference():
    """Checks the vmapped FlowScoreJacobian against a plain per-row
    .backward(gradient=one_hot, retain_graph=True) through get_madnis_score's NORMAL (grad-enabled)
    path -- exact, not approximate. Both sides now run on the FlowMirror, so this pins the batching,
    not the flow itself; tests/beans/test_flow_mirror.py pins the mirror against madspace."""
    proc = _flow_proc()
    torch.manual_seed(0)
    n_train = 5
    v = torch.rand(n_train, proc._madnis_D)
    cond = _cond_rows(proc, n_train)

    op = FlowScoreJacobian(proc, v, cond)
    S = op.assemble()

    for p in proc._flow_inv.parameters():
        p.grad = None
    with torch.enable_grad():
        log_g = proc.get_madnis_score(v, cond)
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
    cond = _cond_rows(proc, 6)
    op = FlowScoreJacobian(proc, v, cond)
    torch.testing.assert_close(op.values(), proc.get_madnis_score(v, cond), rtol=1e-9, atol=1e-9)


# --------------------------------------------------------------------------- FlowTrainer / natgrad


def test_natgrad_step_matches_explicit_gram_solve():
    """The delta FlowTrainer.step applies equals an independently-built GramEighSolver solve on the
    SAME (S, c) -- no line search, so the applied step is exactly lr * delta_flat."""
    proc = _flow_proc(mode="natgrad", loss="kl", **LEGACY)
    stash = _stash(proc, 20, seed=3)

    op = FlowScoreJacobian(proc, stash.v, stash.cond)
    c = stash.hat_w.abs()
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
    proc = _flow_proc(mode="natgrad", loss="variance", **LEGACY)
    # abs()**2 constant -> c_centered == 0 exactly
    stash = _stash(proc, 16, seed=4, hat_w=torch.full((16,), 2.0))

    gp = proc._flow_inv.global_params
    before = {n: gp[n].detach().clone() for n in gp}
    proc._flow_trainer.step(stash)
    for n in gp:
        torch.testing.assert_close(gp[n].detach(), before[n], rtol=0, atol=1e-10)


# --------------------------------------------------------------------------- alignment / off-path
# The multi-step training-loss-decreases convergence check lives in
# scripts/madnis_training_driver.py (manual driver, not the unit suite -- no-heavy-e2e rule).


def test_train_stash_hat_w_matches_integrand_at_stashed_indices():
    """Exact alignment check for the NATGRAD stash path: independently reconstruct the subsample
    `idx` (same seed, same torch.randperm call -- without replacement, so the trainer's tail holdout
    stays disjoint from the solve rows) without reading any of proc's internals, then recompute
    hat_w from `integrand` alone via the production formula and compare exactly -- a
    shape/finiteness-only check would not catch a misaligned index.

    Also pins the DELIVERABLE weighting: each outer row enters with w(y1)/q(y1) (the 2*E1*H factor
    rides in via _train_denom on the step-term path; a direct collision_contribution call has no C/H
    context), normalized globally (not per row) after the scale-free amax normalization."""
    proc = _flow_proc(mode="natgrad", train_fraction=1 / 9)
    p = proc.particles[0]
    p.prepare(torch.zeros(6, 0))
    y1, _ = p.sample(1)
    proc._rng.manual_seed(123)
    torch.manual_seed(6)
    proc.collision_contribution(48, y1=y1, breakdown=False)

    stash = proc._train_stash
    integrand = proc.results["integrand"]
    n_flat = integrand.numel()
    n_train = proc._flow_trainer.train_size(n_flat)
    idx = torch.randperm(n_flat, generator=torch.Generator().manual_seed(123))[:n_train]

    y1_flat = y1.reshape(-1)
    row_weight = p.g_weight(y1_flat) / p.outer_log_prob(y1_flat).exp().clamp(min=proc.tiny)
    weighted = (row_weight.reshape(-1, 1) * integrand).reshape(-1)
    weighted = weighted / weighted.abs().amax().clamp(min=proc.tiny)
    expected_hat_w = weighted[idx] / weighted.abs().mean().clamp(min=proc.tiny)
    assert stash.v.shape == (32, proc._madnis_D)
    torch.testing.assert_close(stash.hat_w, expected_hat_w, rtol=0, atol=0)
    # the tail rows are the holdout split, sized by the trainer's own formula
    assert stash.n_val == proc._flow_trainer.holdout_size(n_train)
    assert 0.0 < stash.pool_ess <= 1.0  # pool-level Kish fraction (the `ess` diagnostic)
    # the condition and the outer row travel with the same index: row = flat idx // inner samples
    torch.testing.assert_close(stash.row, idx // integrand.shape[1], rtol=0, atol=0)
    cond_full = proc._flow_cond.columns(proc, y1)
    torch.testing.assert_close(stash.cond, cond_full[stash.row], rtol=0, atol=0)


def test_train_stash_gd_resamples_the_minibatch_by_its_loss_weight():
    """The gd stash path importance-resamples the minibatch with p ~ c (the loss's own regression
    weight) and hands the trainer UNIFORM rows (hat_w = +-1): the deliverable weight rides in the
    row selection. Replays the multinomial with the same seeded generator, checks every sampled row
    carries positive c, and that the resampled index frequencies follow c (the law, not just the
    draw)."""
    proc = _flow_proc(mode="gd", loss="variance", lr=1e-3, train_fraction=1 / 9)
    p = proc.particles[0]
    p.prepare(torch.zeros(6, 0))
    y1, _ = p.sample(1)
    proc._rng.manual_seed(123)
    torch.manual_seed(6)
    proc.collision_contribution(48, y1=y1, breakdown=False)

    stash = proc._train_stash
    integrand = proc.results["integrand"]
    y1_flat = y1.reshape(-1)
    row_weight = p.g_weight(y1_flat) / p.outer_log_prob(y1_flat).exp().clamp(min=proc.tiny)
    weighted = (row_weight.reshape(-1, 1) * integrand).reshape(-1)
    weighted = weighted / weighted.abs().amax().clamp(min=proc.tiny)
    c = weighted.square()  # loss=variance
    n_train = proc._flow_trainer.train_size(c.numel())
    idx = torch.multinomial(
        c, n_train, replacement=True, generator=torch.Generator().manual_seed(123)
    )
    torch.testing.assert_close(stash.idx, idx, rtol=0, atol=0)
    torch.testing.assert_close(stash.hat_w, weighted[idx].sign(), rtol=0, atol=0)
    assert bool((c[stash.idx] > 0).all())  # a zero-weight row can never be selected
    assert stash.n_val == 0  # gd has no holdout
    assert bool((stash.hat_w.abs() == 1.0).all())
    # pool_ess is the pre-resampling Kish fraction of c over the whole grid
    expected_ess = float(c.sum()) ** 2 / (float(c.square().sum()) * c.numel())
    assert stash.pool_ess == pytest.approx(expected_ess, rel=1e-12)


def test_for_training_false_leaves_no_stash():
    """Diagnostic callers (shadow redraw) pass for_training=False through get_collision_step_term;
    the trainer stash must stay unarmed there and armed on the default (solve-path) call."""
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=1.0, is_boson=True)
    bath = _MadnisMockBath(
        [p], (0, 0), (0, 0, 0), madnis=OmegaConf.merge(MADNIS_CFG, {"training": TRAIN_CFG})
    )
    p.prepare(torch.zeros(6, 0))
    bath._ensure_madnis(torch.device("cpu"))
    proc = bath.process_list[0]
    y1, _ = p.sample(1)
    bath.get_collision_step_term(y1, 32, for_training=False)
    assert proc._train_stash is None
    bath.get_collision_step_term(y1, 32)
    assert proc._train_stash is not None


def test_no_stash_when_training_mode_null():
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=1.0, is_boson=True)
    bath = _MadnisMockBath(
        [p], (0, 0), (0, 0, 0), madnis=MADNIS_CFG
    )  # no training block -> mode null
    p.prepare(torch.zeros(6, 0))
    bath._ensure_madnis(torch.device("cpu"))
    proc = bath.process_list[0]
    assert proc._flow_trainer is None
    y1, _ = p.sample(1)
    proc.collision_contribution(32, y1=y1, breakdown=False)
    assert proc._train_stash is None


def test_march_updates_false_freezes_the_flow_in_march():
    """training.march_updates=false: the stepper's during_march call drops the stash without
    touching the flow (frozen after pretrain); the pretrain-style call still trains."""
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=1.0, is_boson=True)
    train_cfg = OmegaConf.merge(TRAIN_CFG, {"mode": "gd", "lr": 1e-3, "march_updates": False})
    cfg = OmegaConf.merge(MADNIS_CFG, {"loss": "variance", "training": train_cfg})
    bath = _MadnisMockBath([p], (0, 0), (0, 0, 0), madnis=cfg)
    p.prepare(torch.zeros(6, 0))
    bath._ensure_madnis(torch.device("cpu"))
    proc = bath.process_list[0]
    y1, _ = p.sample(1)
    proc.collision_contribution(32, y1=y1, breakdown=False)
    assert proc._train_stash is not None
    theta0 = {k: t.clone() for k, t in proc._flow_fwd.global_params.items()}
    assert bath.madnis_training_step(during_march=True) == {}
    assert proc._train_stash is None
    for k, t in proc._flow_fwd.global_params.items():
        torch.testing.assert_close(t, theta0[k], rtol=0, atol=0)
    proc.collision_contribution(32, y1=y1, breakdown=False)
    diags = bath.madnis_training_step()  # the pretrain call carries no during_march
    assert diags and all(d is not None for d in diags.values())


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
    bath_on = _MadnisMockBath(
        [p], (0, 0), (0, 0, 0), madnis=OmegaConf.merge(MADNIS_CFG, {"training": TRAIN_CFG})
    )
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


# --------------------------------------------------------------------------- Track A: TR / holdout / LM


def _stash(proc, n_train, seed, hat_w=None):
    torch.manual_seed(seed)
    v = torch.rand(n_train, proc._madnis_D)
    cond = _cond_rows(proc, n_train)
    log_q_bar = proc.get_madnis_score(v, cond).detach()
    if hat_w is None:
        hat_w = torch.rand(n_train) + 0.1
    # n_val via the trainer's own split, as _finish_train_stash does in production
    n_val = proc._flow_trainer.holdout_size(n_train)
    # row: every mock march has condition width 0, so the i_rest narrowing ignores it
    return TrainStash(v, log_q_bar, cond, torch.zeros(n_train, dtype=torch.long), hat_w, n_val)


def test_trust_region_caps_the_applied_step():
    """Tiny trust_region_c: the APPLIED delta satisfies ||S delta||^2 / n <= c against an S assembled
    at the pre-step theta -- the exact metric the cap is defined in."""
    c_tr = 1e-8
    proc = _flow_proc(loss="kl", line_search=False, lm=dict(enabled=False), trust_region_c=c_tr)
    stash = _stash(proc, 20, seed=11)
    op = FlowScoreJacobian(proc, stash.v, stash.cond)
    S = op.assemble()
    gp = proc._flow_inv.global_params
    before = {n: gp[n].detach().clone() for n in gp}
    diag = proc._flow_trainer.step(stash)
    delta = torch.cat([(gp[n].detach() - before[n]).reshape(-1) for n in op._names])
    mns = float((S @ delta).square().sum()) / stash.v.shape[0]
    assert diag["cap_active"] is True
    assert mns == pytest.approx(c_tr, rel=1e-6)


class _TinyOp:
    """Solver-facing double: fixed dense J, identity unflatten."""

    def __init__(self, J):
        self.J = J

    def assemble(self, chunk_size=None):
        return self.J

    def unflatten(self, flat):
        return flat


def test_refilter_matches_fresh_factorize():
    """refilter(s1) == a fresh factorize at diag_shift=s1 (same applied inverse, same rank) for every
    spectral solver; GradientSolver has no spectrum and raises."""
    torch.manual_seed(12)
    op = _TinyOp(torch.randn(6, 9))
    r = torch.rand(6)
    s0, s1 = 1e-5, 1e-3
    for cls in (GramEighSolver, NaiveEighSolver, AssembledSVDSolver, TruncatedSVDSolver):
        a = cls(rcond=None, diag_shift=s0)
        torch.manual_seed(13)  # svd_lowrank draws random projections
        a.factorize(op, r)
        a.refilter(s1)
        b = cls(rcond=None, diag_shift=s1)
        torch.manual_seed(13)
        b.factorize(op, r)
        torch.testing.assert_close(a.apply_pinv(a.rhs), b.apply_pinv(b.rhs), rtol=1e-9, atol=1e-12)
        assert a.rank == b.rank and a.diag_shift == s1
    g = GradientSolver()
    g.factorize(op, r)
    with pytest.raises(NotImplementedError):
        g.refilter(s1)


def _solve_rows(trainer):
    """Rows handed to the solver, recorded at factorize time -- step() releases the cached J."""
    seen = []
    inner = trainer.solver.factorize

    def spy(op, r, **kwargs):
        seen.append(int(r.numel()))
        return inner(op, r, **kwargs)

    trainer.solver.factorize = spy
    return seen


def test_holdout_split_feeds_solver_and_val_diagnostics():
    proc = _flow_proc(loss="kl", holdout_frac=0.25)
    stash = _stash(proc, 64, seed=14)
    seen = _solve_rows(proc._flow_trainer)
    diag = proc._flow_trainer.step(stash)
    assert seen == [48]  # 64 - round(0.25*64) solve rows
    assert diag["loss_val_pre"] is not None
    proc0 = _flow_proc(loss="kl", holdout_frac=0.0)
    seen0 = _solve_rows(proc0._flow_trainer)
    diag0 = proc0._flow_trainer.step(_stash(proc0, 64, seed=14))  # its own n_val (= 0)
    assert seen0 == [64]
    assert diag0["loss_val_pre"] is None and diag0["loss_val_post"] is None


def test_forced_rejection_restores_theta_and_raises_diag_shift():
    """Impossible accept margin: every candidate + every LM retry rejects -> theta untouched,
    step_scale/gnorm 0, diag_shift raised by raise_factor^max_retries and KEPT for the next step."""
    proc = _flow_proc(loss="kl", accept_margin_sem=-1e30)
    stash = _stash(proc, 64, seed=15)
    gp = proc._flow_inv.global_params
    before = {n: gp[n].detach().clone() for n in gp}
    diag = proc._flow_trainer.step(stash)
    assert diag["step_scale"] == 0.0 and diag["gnorm"] == 0.0
    for n in gp:
        torch.testing.assert_close(gp[n].detach(), before[n], rtol=0, atol=0)
    assert diag["diag_shift"] == pytest.approx(1e-3)  # 1e-5 * 10^2
    assert proc._flow_trainer.diag_shift == pytest.approx(1e-3)


def test_lm_decay_on_clean_uncapped_accept():
    proc = _flow_proc(loss="kl", accept_margin_sem=1e30, trust_region_c=1e30)
    stash = _stash(proc, 64, seed=16)
    diag = proc._flow_trainer.step(stash)
    assert diag["step_scale"] == 1.0 and diag["cap_active"] is False
    assert diag["diag_shift"] == pytest.approx(5e-6)  # 1e-5 / decay_factor


def test_natgrad_guards_raise():
    with pytest.raises(ValueError, match="lr"):
        _flow_proc(mode="natgrad", lr=0.5)
    with pytest.raises(ValueError, match="line_search"):
        _flow_proc(mode="natgrad", line_search=False)  # lm.enabled left true
    # GradientSolver has no spectrum to refilter: LM would only die at the first rejected step,
    # arbitrarily deep into a march, so the composition is refused at construction
    with pytest.raises(ValueError, match="lm"):
        _flow_proc(mode="natgrad", solver=dict(name="gradient"))


def test_ess_diagnostic_formula_and_gd_diag_keys():
    proc = _flow_proc(mode="gd", loss="variance", lr=1e-3)
    hat_w = torch.linspace(0.1, 1.0, 16)
    c = hat_w.square()
    expected = float(c.sum()) ** 2 / (float(c.square().sum()) * 16)
    diag = proc._flow_trainer.step(_stash(proc, 16, seed=17, hat_w=hat_w))
    assert diag["ess"] == pytest.approx(expected)
    for key in ("loss_val_pre", "loss_val_post", "metric_norm_sq", "cap_active", "diag_shift"):
        assert diag[key] is None


def test_det_fwd_inv_roundtrip_survives_a_training_update():
    """fwd/inv share global-param storage -- confirm an IN-PLACE natgrad update to _flow_inv's params
    is seen by _flow_fwd too: det_fwd(u)*det_inv(fwd(u)) == 1 still holds post-update."""
    proc = _flow_proc(mode="natgrad", loss="variance", **LEGACY)
    proc._flow_trainer.step(_stash(proc, 24, seed=10))

    u = torch.rand(8, proc._madnis_D)
    cond = _cond_rows(proc, 8)
    v_fwd, det_fwd = proc._flow_apply(proc._flow_fwd, u, cond)
    _, det_inv = proc._flow_apply(proc._flow_inv, v_fwd, cond)
    torch.testing.assert_close(det_fwd * det_inv, torch.ones_like(det_fwd), rtol=1e-6, atol=1e-8)


# --------------------------------------------------------------------------- condition-conditional march


def _rho_march_proc(n_rows=4):
    """A term whose particles sit at a multi-row condition -- what a condition-conditional march prepares."""
    torch.set_default_dtype(torch.float64)
    condition = torch.linspace(-1.0, 1.0, n_rows).unsqueeze(-1)
    p = _learned_particle(mass=1.0, is_boson=True)
    p.prepare(condition)
    cfg = OmegaConf.merge(MADNIS_CFG, {"loss": "kl", "training": TRAIN_CFG})
    bath = _MadnisMockBath([p], (0, 0), (0, 0), madnis=cfg)
    bath._ensure_madnis(torch.device("cpu"))
    return bath.process_list[0], condition


def test_i_rest_gather_matches_each_rows_control_point():
    """Training rows mix outer rows, so with control points the i_rest particles must be prepared at
    the row each training row came from (a single narrowed row would be the wrong state)."""
    proc, condition = _rho_march_proc()
    row = torch.tensor([2, 0, 3, 0, 1])
    with proc.i_rest_prepared(row):
        torch.testing.assert_close(proc.particles[0].condition, condition[row], rtol=0, atol=0)
    torch.testing.assert_close(proc.particles[0].condition, condition, rtol=0, atol=0)  # restored

    plain = _flow_proc()  # no control points -> the cheap narrow-to-one-row path, unchanged
    with plain.i_rest_prepared(torch.zeros(5, dtype=torch.long)):
        assert plain.particles[0].condition.shape[0] == 1


def test_training_step_on_a_rho_conditional_march():
    """End-to-end at unit scale: the draw stashes condition-conditioned rows, and the trainer consumes them
    (this composition raised at build_stepper before the flow could be conditioned)."""
    proc, condition = _rho_march_proc()
    assert proc._flow_cond.names == ("y1", "condition") and proc._flow_cond.dim == 2
    torch.manual_seed(21)
    y1, _ = proc.particles[0].sample(1)
    proc.collision_contribution(24, y1=y1.reshape(-1, 1), breakdown=False)
    stash = proc._train_stash
    assert stash.cond.shape[-1] == 2
    torch.testing.assert_close(stash.cond[:, 1:], condition[stash.row], rtol=0, atol=0)

    gp = proc._flow_inv.global_params
    before = {n: gp[n].detach().clone() for n in gp}
    diag = proc._flow_trainer.step(stash)
    assert diag is not None and diag["step_scale"] > 0.0
    assert any(not torch.equal(gp[n].detach(), before[n]) for n in gp)
    torch.testing.assert_close(
        proc.particles[0].condition, condition, rtol=0, atol=0
    )  # state restored


def test_gd_step_leaves_the_distribution_function_gradients_alone():
    """Under a conditional march the score graph runs through the particle's own re-prepared
    proposal, so a bare loss.backward() accumulates the FLOW loss into the DF parameters' .grad
    (measured 1.03 there). backward(inputs=...) must confine it to the flow's own params."""
    proc, condition = _rho_march_proc()
    proc._flow_trainer = FlowTrainer(
        proc, "kl", OmegaConf.merge(TRAIN_CFG, {"mode": "gd", "lr": 1e-3})
    )
    torch.manual_seed(21)
    y1, _ = proc.particles[0].sample(1)
    proc.collision_contribution(24, y1=y1.reshape(-1, 1), breakdown=False)

    df_params = [q for q in proc.particles[0].parameters() if q.requires_grad]
    assert df_params, "the fixture must carry learnable DF parameters for this to mean anything"
    for q in df_params:
        q.grad = None
    assert proc._flow_trainer.step(proc._train_stash) is not None
    assert all(q.grad is None or float(q.grad.abs().sum()) == 0.0 for q in df_params)


# --------------------------------------------------------------------------- flow persistence (B4)


def _flow_bath(particle):
    return _MadnisMockBath(
        [particle], (0, 0), (0, 0, 0), madnis=OmegaConf.merge(MADNIS_CFG, {"training": TRAIN_CFG})
    )


def test_madnis_state_roundtrip_reproduces_scores():
    """Save -> fresh bath -> load: the reloaded flow scores fixed v identically. Guards the warm-start
    path, where flows are built lazily and the state is applied inside _init_madnis."""
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))
    src = _flow_bath(p)
    src._ensure_madnis(torch.device("cpu"))
    proc = src.process_list[0]
    stash = _stash(proc, 12, seed=4)
    proc._flow_trainer.step(stash)  # move off identity

    dst = _flow_bath(p)
    dst.load_madnis_state(src.madnis_state_dict())
    dst._ensure_madnis(torch.device("cpu"))
    torch.testing.assert_close(
        dst.process_list[0].get_madnis_score(stash.v, stash.cond),
        proc.get_madnis_score(stash.v, stash.cond),
        rtol=1e-12,
        atol=1e-12,
    )


def test_madnis_state_load_rejects_mismatched_keys():
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))
    bath = _flow_bath(p)
    bath.load_madnis_state({bath.process_keys()[0]: {"nonsense": torch.zeros(1)}})
    with pytest.raises(ValueError, match="does not match this flow"):
        bath._ensure_madnis(torch.device("cpu"))


def test_madnis_trainers_builds_flows_and_lists_them():
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))
    bath = _flow_bath(p)
    assert bath.process_list[0]._flow_fwd is None
    trainers = bath.madnis_trainers(torch.device("cpu"))
    assert len(trainers) == 1 and trainers[0] is bath.process_list[0]._flow_trainer
