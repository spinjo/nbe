"""Online MadNIS flow training: finish_stash, train_step, and the bath/stepper hook wiring."""

import pytest
import torch

from beans.madnis import TrainStash, apply_function

from ..conftest import direct_particle
from .conftest import MADNIS_CFG, madnis_bath


def _flow_proc(**train_overrides):
    """A built madnis collision term on a one-row unconditional particle."""
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))  # sets p.mass; shape[0]=1 broadcasts against any score() batch
    cfg = {**MADNIS_CFG, "training": {**MADNIS_CFG["training"], **train_overrides}}
    bath = madnis_bath([p], (0, 0), (0, 0, 0), madnis=cfg)
    bath.madnis.build(torch.device("cpu"))
    return bath.process_list[0]


def _cond_rows(proc, n):
    """Condition rows for a hand-made training batch (the mock flows are y1-conditioned like
    production)."""
    return 2 * torch.rand(n, proc.madnis.condition_dim) - 1


def _draw_and_stash(proc, nsamples, y1, denom):
    """One solve-path draw as the bath makes it: the contribution, then its training stash."""
    integrand = proc.collision_contribution(nsamples, y1=y1)["net"]
    proc.madnis.finish_stash(integrand, y1, denom)
    return integrand


# --------------------------------------------------------------------------- alignment / off-path


def test_train_size_counts_inner_samples_per_outer_row():
    """train_nsamples is a per-outer-row inner-MC count, not a share of the pool: the update's row
    count scales with the outer batch and is blind to nsamples, until it runs out of pool."""
    sampler = _flow_proc(train_nsamples=3).madnis
    assert sampler.train_size((16, 1000)) == 48
    assert sampler.train_size((16, 250)) == 48  # nsamples moves, the flow's cut does not
    assert sampler.train_size((16, 2)) == 32  # capped by the pool
    assert sampler.train_size((1, 5)) == 3
    single = _flow_proc(train_nsamples=1).madnis
    assert single.train_size((1, 5)) == 2  # floored: a 1-row batch is degenerate


def test_finish_stash_resamples_the_minibatch_by_its_loss_weight():
    """finish_stash importance-resamples the minibatch with p proportional to the loss's own
    regression weight c and hands the trainer uniform rows, so the weight rides in the selection."""
    proc = _flow_proc(train_nsamples=5)
    p = proc.particles[0]
    p.prepare(torch.zeros(6, 0))
    y1, _ = p.sample(1)
    proc.madnis.rng.manual_seed(123)
    denom = 2.0 + torch.arange(6.0).reshape(-1, 1)  # the bath's own 2*E1*H, per outer row
    torch.manual_seed(6)
    integrand = _draw_and_stash(proc, 48, y1, denom)

    stash = proc.madnis.stash
    y1_flat = y1.reshape(-1)
    q_outer = p.outer_log_prob(y1_flat).exp().clamp(min=proc.tiny)
    row_weight = p.g_weight(y1_flat) / q_outer / denom.reshape(-1)
    weighted = (row_weight.reshape(-1, 1) * integrand).reshape(-1)
    weighted = weighted / weighted.abs().amax().clamp(min=proc.tiny)
    c = weighted.square()
    n_train = proc.madnis.train_size(integrand.shape)  # (Ns, N)
    idx = torch.multinomial(
        c, n_train, replacement=True, generator=torch.Generator().manual_seed(123)
    )
    torch.testing.assert_close(stash.row, idx // integrand.shape[1], rtol=0, atol=0)
    assert bool((c[idx] > 0).all())  # a zero-weight row can never be selected
    # pool_ess is the pre-resampling Kish fraction of c over the whole grid
    expected_ess = float(c.sum()) ** 2 / (float(c.square().sum()) * c.numel())
    assert stash.pool_ess == pytest.approx(expected_ess, rel=1e-12)


def test_for_training_false_leaves_no_stash():
    """for_training=False is the diagnostic shadow redraw, so the trainer stash must stay unarmed
    there and armed on the default solve-path call."""
    p = direct_particle(mass=1.0, is_boson=True)
    bath = madnis_bath([p], (0, 0), (0, 0, 0), madnis=MADNIS_CFG)
    p.prepare(torch.zeros(6, 0))
    bath.madnis.build(torch.device("cpu"))
    proc = bath.process_list[0]
    y1, _ = p.sample(1)
    bath.get_collision_step_term(y1, 32, for_training=False)
    assert proc.madnis.stash is None
    bath.get_collision_step_term(y1, 32)
    assert proc.madnis.stash is not None


# --------------------------------------------------------------------------- diagnostics


def _stash(proc, n_train, seed, pool_ess=0.5):
    torch.manual_seed(seed)
    v = torch.rand(n_train, proc.madnis.dim)
    cond = _cond_rows(proc, n_train)
    log_q_bar = proc.madnis.score(v, cond).detach()
    # row: every mock march has condition width 0, so the i_rest narrowing ignores it
    return TrainStash(v, log_q_bar, cond, torch.zeros(n_train, dtype=torch.long), pool_ess)


def test_step_diagnostics_report_the_pool_ess():
    """ess is the pool-level Kish fraction finish_stash measured, reported verbatim because the
    resampled minibatch is uniform by construction."""
    proc = _flow_proc()
    proc.madnis.stash = _stash(proc, 16, seed=17, pool_ess=0.37)
    diag = proc.madnis.train_step()
    assert diag["ess"] == 0.37
    assert proc.madnis.stash is None  # consumed
    # the keys stepper.py records under madnis_*
    assert set(diag) == {"gnorm", "ess"}


def test_det_fwd_inv_roundtrip_survives_a_training_update():
    """fwd and inv share global-param storage, so det_fwd(u)*det_inv(fwd(u)) == 1 still holds
    after a training update writes into flow_inv's params in place."""
    proc = _flow_proc()
    m = proc.madnis
    m.stash = _stash(proc, 24, seed=10)
    m.train_step()

    u = torch.rand(8, m.dim)
    cond = _cond_rows(proc, 8)
    v_fwd, det_fwd = apply_function(m.flow_fwd, u, cond)
    _, det_inv = apply_function(m.flow_inv, v_fwd, cond)
    torch.testing.assert_close(det_fwd * det_inv, torch.ones_like(det_fwd), rtol=1e-6, atol=1e-8)


# ------------------------------------------------------------------- condition-conditional march


def _rho_march_proc(n_rows=4):
    """A term whose particles sit at the multi-row condition a conditional march prepares."""
    condition = torch.linspace(-1.0, 1.0, n_rows).unsqueeze(-1)
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(condition)
    bath = madnis_bath([p], (0, 0), (0, 0), madnis=MADNIS_CFG)
    bath.madnis.build(torch.device("cpu"))
    return bath.process_list[0], condition


def test_i_rest_gather_matches_each_rows_control_point():
    """Training rows mix outer rows, so with control points each i_rest particle must be prepared
    at the row its training row came from."""
    proc, condition = _rho_march_proc()
    row = torch.tensor([2, 0, 3, 0, 1])
    with proc.madnis.i_rest_prepared(row):
        torch.testing.assert_close(proc.particles[0].condition, condition[row], rtol=0, atol=0)
    torch.testing.assert_close(proc.particles[0].condition, condition, rtol=0, atol=0)  # restored

    plain = _flow_proc()  # no control points -> the cheap narrow-to-one-row path, unchanged
    with plain.madnis.i_rest_prepared(torch.zeros(5, dtype=torch.long)):
        assert plain.particles[0].condition.shape[0] == 1


def test_training_step_on_a_rho_conditional_march():
    """End to end at unit scale: the draw stashes condition-conditioned rows and the trainer
    consumes them, leaving the particle's own state restored."""
    proc, condition = _rho_march_proc()
    assert proc.madnis.n_condition == 1 and proc.madnis.condition_dim == 2
    torch.manual_seed(21)
    y1, _ = proc.particles[0].sample(1)
    _draw_and_stash(proc, 24, y1.reshape(-1, 1), torch.full((4, 1), 2.0))
    stash = proc.madnis.stash
    assert stash.cond.shape[-1] == 2
    torch.testing.assert_close(stash.cond[:, 1:], condition[stash.row], rtol=0, atol=0)

    gp = proc.madnis.flow_inv.global_params
    before = {n: gp[n].detach().clone() for n in gp}
    diag = proc.madnis.train_step()
    assert diag is not None and diag["gnorm"] > 0.0
    assert any(not torch.equal(gp[n].detach(), before[n]) for n in gp)
    torch.testing.assert_close(
        proc.particles[0].condition, condition, rtol=0, atol=0
    )  # state restored


def test_train_step_leaves_the_distribution_function_gradients_alone():
    """Under a conditional march the score graph runs through the particle's own re-prepared
    proposal, so the update must confine its gradients to the flow's own params."""
    proc, _ = _rho_march_proc()
    torch.manual_seed(21)
    y1, _ = proc.particles[0].sample(1)
    _draw_and_stash(proc, 24, y1.reshape(-1, 1), torch.full((4, 1), 2.0))

    df_params = [q for q in proc.particles[0].parameters() if q.requires_grad]
    assert df_params, "the fixture must carry learnable DF parameters for this to mean anything"
    for q in df_params:
        q.grad = None
    assert proc.madnis.train_step() is not None
    assert all(q.grad is None or float(q.grad.abs().sum()) == 0.0 for q in df_params)


# --------------------------------------------------------------------------- flow persistence


def _flow_bath(particle):
    """An unbuilt madnis bath, for the save/load round trip."""
    return madnis_bath([particle], (0, 0), (0, 0, 0), madnis=MADNIS_CFG)


def test_madnis_state_roundtrip_reproduces_scores():
    """Save, then load into a fresh bath: the reloaded flow scores fixed v identically, which is
    the warm-start path where flows are built lazily and the state is applied at construction."""
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))
    src = _flow_bath(p)
    src.madnis.build(torch.device("cpu"))
    proc = src.process_list[0]
    stash = _stash(proc, 12, seed=4)
    proc.madnis.stash = stash
    proc.madnis.train_step()  # move off identity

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
    """A state dict whose keys do not match the flow must fail loudly at build."""
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))
    bath = _flow_bath(p)
    bath.madnis.load_state({bath.process_keys()[0]: {"nonsense": torch.zeros(1)}})
    with pytest.raises(ValueError, match="does not match this flow"):
        bath.madnis.build(torch.device("cpu"))
