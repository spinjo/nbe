"""Online MadNIS flow training: FlowTrainer (variance/kl) and the bath.py/stepper.py stash+hook
wiring.

Kept light (no march / no heavy e2e): tiny flows, small batches, reuses the mock bath/particle helpers
from test_madnis_sampling.py.
"""

import pytest
import torch
from omegaconf import OmegaConf

from beans.natgrad.flow_trainer import FlowTrainer, TrainStash
from tests.beans.test_madnis_sampling import (
    MADNIS_CFG,
    _learned_particle,
    _MadnisMockBath,
)

TRAIN_CFG = dict(
    mode="gd",
    lr=1e-3,
    train_fraction=0.25,
    init_seed=None,
    march_updates=True,
)


def _flow_proc(mode="gd", loss="variance", device="cpu", **train_overrides):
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


# --------------------------------------------------------------------------- alignment / off-path
# The multi-step training-loss-decreases convergence check lives in
# scripts/madnis_training_driver.py (manual driver, not the unit suite -- no-heavy-e2e rule).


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


# --------------------------------------------------------------------------- diagnostics


def _stash(proc, n_train, seed, hat_w=None):
    torch.manual_seed(seed)
    v = torch.rand(n_train, proc._madnis_D)
    cond = _cond_rows(proc, n_train)
    log_q_bar = proc.get_madnis_score(v, cond).detach()
    if hat_w is None:
        hat_w = torch.rand(n_train) + 0.1
    # row: every mock march has condition width 0, so the i_rest narrowing ignores it
    return TrainStash(v, log_q_bar, cond, torch.zeros(n_train, dtype=torch.long), hat_w)


def test_ess_diagnostic_formula():
    proc = _flow_proc(loss="variance")
    hat_w = torch.linspace(0.1, 1.0, 16)
    c = hat_w.square()
    expected = float(c.sum()) ** 2 / (float(c.square().sum()) * 16)
    diag = proc._flow_trainer.step(_stash(proc, 16, seed=17, hat_w=hat_w))
    assert diag["ess"] == pytest.approx(expected)
    assert set(diag) == set(FlowTrainer._DIAG_KEYS)


def test_det_fwd_inv_roundtrip_survives_a_training_update():
    """fwd/inv share global-param storage -- confirm an IN-PLACE update to _flow_inv's params is
    seen by _flow_fwd too: det_fwd(u)*det_inv(fwd(u)) == 1 still holds post-update."""
    proc = _flow_proc(loss="variance")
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
