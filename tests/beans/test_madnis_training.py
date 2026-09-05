"""Online MadNIS flow training: FlowTrainer (variance/kl) and the bath.py/stepper.py stash+hook
wiring.

Kept light (no march / no heavy e2e): tiny flows, small batches.
"""

import pytest
import torch
from omegaconf import OmegaConf

from beans import phasespace
from beans.madnis import FlowTrainer, TrainStash

from ..conftest import direct_particle
from .conftest import MADNIS_CFG, TRAIN_CFG, madnis_bath


def _flow_proc(loss="variance", device="cpu", **train_overrides):
    if device != "cpu":  # conftest restores; the manual driver sets it per run
        torch.set_default_device(device)
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))  # sets p.mass; shape[0]=1 broadcasts against any score() batch
    train_cfg = OmegaConf.merge(TRAIN_CFG, dict(train_overrides))
    cfg = OmegaConf.merge(MADNIS_CFG, {"loss": loss, "training": train_cfg})
    bath = madnis_bath([p], (0, 0), (0, 0, 0), madnis=cfg)
    bath.madnis.build(torch.device(device))
    return bath.process_list[0]


def _cond_rows(proc, n):
    """Condition rows for a hand-made training batch (the mock flows are y1-conditioned like
    production)."""
    return 2 * torch.rand(n, proc.madnis.condition.dim) - 1


# --------------------------------------------------------------------------- alignment / off-path
# The multi-step training-loss-decreases convergence check lives in
# scripts/madnis_training_driver.py, a manual driver rather than part of the unit suite.


def test_train_size_counts_inner_samples_per_outer_row():
    """train_nsamples is a per-outer-row inner-MC count, not a share of the pool: the update's row
    count scales with the outer batch and is blind to nsamples, until it runs out of pool."""
    trainer = _flow_proc(train_nsamples=3).madnis.trainer
    assert trainer.train_size((16, 1000)) == 48
    assert trainer.train_size((16, 250)) == 48  # nsamples moves, the flow's cut does not
    assert trainer.train_size((16, 2)) == 32  # capped by the pool
    assert trainer.train_size((1, 5)) == 3
    single = _flow_proc(train_nsamples=1).madnis.trainer
    assert single.train_size((1, 5)) == 2  # floored: a 1-row batch is degenerate


def test_train_stash_gd_resamples_the_minibatch_by_its_loss_weight():
    """The gd stash path importance-resamples the minibatch with p ~ c (the loss's own regression
    weight) and hands the trainer uniform rows (hat_w = +-1): the deliverable weight rides in the
    row selection. Replays the multinomial with the same seeded generator, checks every sampled row
    carries positive c, and that the resampled index frequencies follow c -- the law, not just the
    draw."""
    proc = _flow_proc(loss="variance", lr=1e-3, train_nsamples=5)
    p = proc.particles[0]
    p.prepare(torch.zeros(6, 0))
    y1, _ = p.sample(1)
    proc.madnis.rng.manual_seed(123)
    denom = 2.0 + torch.arange(6.0).reshape(-1, 1)  # the bath's own 2*E1*H, per outer row
    proc.madnis.train_denom = denom
    torch.manual_seed(6)
    proc.collision_contribution(48, y1=y1, breakdown=False)

    stash = proc.madnis.stash
    integrand = proc.results["integrand"]
    y1_flat = y1.reshape(-1)
    q_outer = p.outer_log_prob(y1_flat).exp().clamp(min=proc.tiny)
    row_weight = p.g_weight(y1_flat) / q_outer / denom.reshape(-1)
    weighted = (row_weight.reshape(-1, 1) * integrand).reshape(-1)
    weighted = weighted / weighted.abs().amax().clamp(min=proc.tiny)
    c = weighted.square()  # loss=variance
    n_train = proc.madnis.trainer.train_size(integrand.shape)  # (Ns, N)
    idx = torch.multinomial(
        c, n_train, replacement=True, generator=torch.Generator().manual_seed(123)
    )
    torch.testing.assert_close(stash.hat_w, weighted[idx].sign(), rtol=0, atol=0)
    assert bool((c[idx] > 0).all())  # a zero-weight row can never be selected
    assert bool((stash.hat_w.abs() == 1.0).all())
    # pool_ess is the pre-resampling Kish fraction of c over the whole grid
    expected_ess = float(c.sum()) ** 2 / (float(c.square().sum()) * c.numel())
    assert stash.pool_ess == pytest.approx(expected_ess, rel=1e-12)


def test_for_training_false_leaves_no_stash():
    """Diagnostic callers (shadow redraw) pass for_training=False through get_collision_step_term;
    the trainer stash must stay unarmed there and armed on the default (solve-path) call."""
    p = direct_particle(mass=1.0, is_boson=True)
    bath = madnis_bath(
        [p], (0, 0), (0, 0, 0), madnis=OmegaConf.merge(MADNIS_CFG, {"training": TRAIN_CFG})
    )
    p.prepare(torch.zeros(6, 0))
    bath.madnis.build(torch.device("cpu"))
    proc = bath.process_list[0]
    y1, _ = p.sample(1)
    bath.get_collision_step_term(y1, 32, for_training=False)
    assert proc.madnis.stash is None
    bath.get_collision_step_term(y1, 32)
    assert proc.madnis.stash is not None


def test_no_stash_when_training_is_disabled():
    p = direct_particle(mass=1.0, is_boson=True)
    bath = madnis_bath([p], (0, 0), (0, 0, 0), madnis=MADNIS_CFG)  # training.enabled=false
    p.prepare(torch.zeros(6, 0))
    bath.madnis.build(torch.device("cpu"))
    proc = bath.process_list[0]
    assert proc.madnis.trainer is None
    y1, _ = p.sample(1)
    proc.collision_contribution(32, y1=y1, breakdown=False)
    assert proc.madnis.stash is None


def test_training_enabled_does_not_change_this_calls_integrand():
    """Enabling the trainer only records a stash for the next external step -- it must not perturb
    the current collision_contribution call's result (same seed => byte-identical integrand)."""
    p = direct_particle(mass=1.0, is_boson=True)  # shared by both baths -> identical sampling
    p.prepare(torch.zeros(6, 0))
    torch.manual_seed(7)
    y1, _ = p.sample(1)

    bath_off = madnis_bath([p], (0, 0), (0, 0, 0), madnis=MADNIS_CFG)
    bath_off.madnis.build(torch.device("cpu"))
    bath_on = madnis_bath(
        [p], (0, 0), (0, 0, 0), madnis=OmegaConf.merge(MADNIS_CFG, {"training": TRAIN_CFG})
    )
    bath_on.madnis.build(torch.device("cpu"))

    # force identical flow params across the two independently-initialized flows
    with torch.no_grad():
        gp_off = bath_off.process_list[0].madnis.flow_fwd.global_params
        gp_on = bath_on.process_list[0].madnis.flow_fwd.global_params
        for n_off, n_on in zip(sorted(gp_off), sorted(gp_on), strict=True):
            gp_on[n_on].data.copy_(gp_off[n_off].data)

    bath_on.process_list[0].madnis.train_denom = torch.ones(6, 1)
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
    assert bath_on.process_list[0].madnis.stash is not None
    assert bath_off.process_list[0].madnis.stash is None


# --------------------------------------------------------------------------- diagnostics


def _stash(proc, n_train, seed, pool_ess=0.5):
    torch.manual_seed(seed)
    v = torch.rand(n_train, proc.madnis.dim)
    cond = _cond_rows(proc, n_train)
    log_q_bar = proc.madnis.score(v, cond).detach()
    hat_w = torch.rand(n_train) + 0.1
    # row: every mock march has condition width 0, so the i_rest narrowing ignores it
    return TrainStash(v, log_q_bar, cond, torch.zeros(n_train, dtype=torch.long), hat_w, pool_ess)


def test_step_diagnostics_report_the_pool_ess():
    """ess is the pool-level Kish fraction finish_stash measured -- the resampled minibatch is
    uniform by construction -- so step reports it verbatim."""
    proc = _flow_proc(loss="variance")
    diag = proc.madnis.trainer.step(_stash(proc, 16, seed=17, pool_ess=0.37))
    assert diag["ess"] == 0.37
    # the keys stepper.py records under madnis_*
    assert set(diag) == {"loss_pre", "loss_post", "gnorm", "ess"}


def test_det_fwd_inv_roundtrip_survives_a_training_update():
    """fwd/inv share global-param storage, so an in-place update to flow_inv's params must be seen
    by flow_fwd too: det_fwd(u)*det_inv(fwd(u)) == 1 still holds after the update."""
    proc = _flow_proc(loss="variance")
    m = proc.madnis
    m.trainer.step(_stash(proc, 24, seed=10))

    u = torch.rand(8, m.dim)
    cond = _cond_rows(proc, 8)
    v_fwd, det_fwd = phasespace.apply_function(m.flow_fwd, u, cond)
    _, det_inv = phasespace.apply_function(m.flow_inv, v_fwd, cond)
    torch.testing.assert_close(det_fwd * det_inv, torch.ones_like(det_fwd), rtol=1e-6, atol=1e-8)


# ------------------------------------------------------------------- condition-conditional march


def _rho_march_proc(n_rows=4):
    """A term whose particles sit at the multi-row condition a conditional march prepares."""
    condition = torch.linspace(-1.0, 1.0, n_rows).unsqueeze(-1)
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(condition)
    cfg = OmegaConf.merge(MADNIS_CFG, {"loss": "kl", "training": TRAIN_CFG})
    bath = madnis_bath([p], (0, 0), (0, 0), madnis=cfg)
    bath.madnis.build(torch.device("cpu"))
    proc = bath.process_list[0]
    proc.madnis.train_denom = torch.full((n_rows, 1), 2.0)  # the bath's own 2*E1*H
    return proc, condition


def test_i_rest_gather_matches_each_rows_control_point():
    """Training rows mix outer rows, so with control points the i_rest particles must be prepared at
    the row each training row came from (a single narrowed row would be the wrong state)."""
    proc, condition = _rho_march_proc()
    row = torch.tensor([2, 0, 3, 0, 1])
    with proc.madnis.i_rest_prepared(row):
        torch.testing.assert_close(proc.particles[0].condition, condition[row], rtol=0, atol=0)
    torch.testing.assert_close(proc.particles[0].condition, condition, rtol=0, atol=0)  # restored

    plain = _flow_proc()  # no control points -> the cheap narrow-to-one-row path, unchanged
    with plain.madnis.i_rest_prepared(torch.zeros(5, dtype=torch.long)):
        assert plain.particles[0].condition.shape[0] == 1


def test_training_step_on_a_rho_conditional_march():
    """End-to-end at unit scale: the draw stashes condition-conditioned rows and the trainer
    consumes them. This composition used to raise at build_stepper."""
    proc, condition = _rho_march_proc()
    assert repr(proc.madnis.condition) == "[y1:1,condition:1]" and proc.madnis.condition.dim == 2
    torch.manual_seed(21)
    y1, _ = proc.particles[0].sample(1)
    proc.collision_contribution(24, y1=y1.reshape(-1, 1), breakdown=False)
    stash = proc.madnis.stash
    assert stash.cond.shape[-1] == 2
    torch.testing.assert_close(stash.cond[:, 1:], condition[stash.row], rtol=0, atol=0)

    gp = proc.madnis.flow_inv.global_params
    before = {n: gp[n].detach().clone() for n in gp}
    diag = proc.madnis.trainer.step(stash)
    assert diag is not None and diag["gnorm"] > 0.0
    assert any(not torch.equal(gp[n].detach(), before[n]) for n in gp)
    torch.testing.assert_close(
        proc.particles[0].condition, condition, rtol=0, atol=0
    )  # state restored


def test_gd_step_leaves_the_distribution_function_gradients_alone():
    """Under a conditional march the score graph runs through the particle's own re-prepared
    proposal, so a bare loss.backward() accumulates the flow loss into the distribution-function
    parameters' .grad. backward(inputs=...) must confine it to the flow's own params."""
    proc, condition = _rho_march_proc()
    proc.madnis.trainer = FlowTrainer(proc.madnis, "kl", OmegaConf.merge(TRAIN_CFG, {"lr": 1e-3}))
    torch.manual_seed(21)
    y1, _ = proc.particles[0].sample(1)
    proc.collision_contribution(24, y1=y1.reshape(-1, 1), breakdown=False)

    df_params = [q for q in proc.particles[0].parameters() if q.requires_grad]
    assert df_params, "the fixture must carry learnable DF parameters for this to mean anything"
    for q in df_params:
        q.grad = None
    assert proc.madnis.trainer.step(proc.madnis.stash) is not None
    assert all(q.grad is None or float(q.grad.abs().sum()) == 0.0 for q in df_params)


# --------------------------------------------------------------------------- flow persistence


def _flow_bath(particle):
    return madnis_bath(
        [particle], (0, 0), (0, 0, 0), madnis=OmegaConf.merge(MADNIS_CFG, {"training": TRAIN_CFG})
    )


def test_madnis_state_roundtrip_reproduces_scores():
    """Save -> fresh bath -> load: the reloaded flow scores fixed v identically. Guards the
    warm-start path, where flows are built lazily and the state is applied at construction."""
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))
    src = _flow_bath(p)
    src.madnis.build(torch.device("cpu"))
    proc = src.process_list[0]
    stash = _stash(proc, 12, seed=4)
    proc.madnis.trainer.step(stash)  # move off identity

    dst = _flow_bath(p)
    dst.madnis.load_state(src.madnis.state_dict())
    dst.madnis.build(torch.device("cpu"))
    torch.testing.assert_close(
        dst.process_list[0].madnis.score(stash.v, stash.cond),
        proc.madnis.score(stash.v, stash.cond),
        rtol=1e-12,
        atol=1e-12,
    )


def test_madnis_state_load_rejects_mismatched_keys():
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))
    bath = _flow_bath(p)
    bath.madnis.load_state({bath.process_keys()[0]: {"nonsense": torch.zeros(1)}})
    with pytest.raises(ValueError, match="does not match this flow"):
        bath.madnis.build(torch.device("cpu"))


def test_madnis_trainers_builds_flows_and_lists_them():
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))
    bath = _flow_bath(p)
    assert bath.process_list[0].madnis is None
    trainers = bath.madnis.trainers(torch.device("cpu"))
    assert len(trainers) == 1 and trainers[0] is bath.process_list[0].madnis.trainer
