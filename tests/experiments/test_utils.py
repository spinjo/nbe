"""run_march's resample-retry loop, select-bias telemetry accounting, and the log_step helper.
Fakes only -- no real stepper/collision machinery, per the standing no-heavy-e2e preference."""

import pytest

from beans.telemetry import Telemetry
from experiments.utils import (
    committed_clock,
    enforce_pretrain_gate,
    log_step,
    reinit_pretrain_particles,
    run_march,
)


class _Cfg(dict):
    """Minimal stand-in for the OmegaConf `evolution` node: attribute access + .get(...)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None


def _ev(**kw):
    # exactly the fields run_march reads; the retry floor comes from controller.dlogx_floor
    base = dict(step_control="fixed", max_retries=4, shrink=0.5, max_holds=5)
    base.update(kw)
    return _Cfg(base)


def _rec(converged, flag, reason=None, inj=None, pin_skipped=False, solution_carry=None):
    return {
        "converged": converged,
        "flag": flag,
        "reason": reason,
        "solution_carry": solution_carry,
        "telemetry_inj": inj,  # (inj_n, inj_n_se, inj_E, inj_E_se) species-0, or None
        "pin_skipped": pin_skipped,
        "iters": 1,
        "fres": 1.0,
        "err": None,
    }


class FakeBath:
    """The bath surface run_march itself touches: the inner-MC allocation commit."""

    def __init__(self):
        self.commits = 0

    def commit_allocation(self):
        self.commits += 1


class FakeStepper:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0
        self.call_kwargs = []  # records each run_step call's (old_solutions, dlogx_prevs)
        self.bath = FakeBath()

    def run_step(self, logx, logx_new, **kw):
        self.call_kwargs.append(kw)
        r = self.results[self.calls]
        self.calls += 1
        return r


class FakeFixedController:
    def __init__(self, dlogx):
        self.dlogx = dlogx
        self.dlogx_floor = dlogx  # as FixedStep: on_reject is then a well-defined no-op
        self.on_reject_calls = 0

    def next_dlogx(self, last_result=None):
        return self.dlogx

    def on_reject(self, *, shrink):
        self.on_reject_calls += 1
        self.dlogx = max(self.dlogx * shrink, self.dlogx_floor)
        return self.dlogx


class FakePIController(FakeFixedController):
    def __init__(self, dlogx, dlogx_floor):
        super().__init__(dlogx)
        self.dlogx_floor = dlogx_floor


class FakeTrajectory:
    def __init__(self):
        self.restores = []
        self.snapshots = []

    def restore_nearest(self, logx, condition0):
        self.restores.append(logx)

    def snapshot(self, logx):
        self.snapshots.append(logx)


def _run_one_slot(stepper, controller, ev, telemetry=None):
    trajectory = FakeTrajectory()
    if telemetry is not None:
        telemetry.begin_step()  # the real stepper opens the slot; the fake stepper does not
    march = run_march(
        stepper,
        controller,
        trajectory,
        ev,
        logx0=0.0,
        logx_max=1.0,
        condition0=None,
        telemetry=telemetry,
    )
    return next(march), trajectory


def test_fixed_control_resamples_without_on_reject():
    stepper = FakeStepper(
        [
            _rec(False, "cap", reason="max-iters"),
            _rec(False, "cap", reason="max-iters"),
            _rec(True, "healthy"),
        ]
    )
    controller = FakeFixedController(dlogx=1.0)
    (logx_new, dlogx, last, slot), _traj = _run_one_slot(stepper, controller, _ev())
    assert controller.on_reject_calls == 0
    assert stepper.calls == 3  # 2 resampled attempts, then the commit
    assert slot.held is False


def test_stall_resample_budget_capped_at_one():
    # non-contraction is not a bad-draw problem: a stall gets exactly 1 resample, then holds
    stepper = FakeStepper([_rec(False, "stall", reason="diverged") for _ in range(3)])
    controller = FakeFixedController(dlogx=1.0)
    (logx_new, dlogx, last, slot), _traj = _run_one_slot(stepper, controller, _ev(max_retries=4))
    assert stepper.calls == 2  # the attempt plus its single resample
    assert slot.held is True


def test_held_slot_does_not_advance_and_retries_in_place():
    stepper = FakeStepper(
        [
            _rec(False, "stall", reason="diverged"),  # attempt
            _rec(False, "stall", reason="diverged"),  # its 1 stall resample -> held slot
            _rec(True, "healthy"),  # the in-place retry commits
        ]
    )
    controller = FakeFixedController(dlogx=1.0)
    trajectory = FakeTrajectory()
    march = run_march(
        stepper,
        controller,
        trajectory,
        _ev(),
        logx0=0.0,
        logx_max=1.0,
        condition0=None,
        telemetry=None,
    )
    yields = list(march)
    assert len(yields) == 2  # one held yield + one committed yield, both for the same slot
    assert yields[0][2]["rolled_back"] is True
    assert yields[0][0] == pytest.approx(1.0)  # attempted target
    assert yields[1][2]["rolled_back"] is False
    assert yields[1][0] == pytest.approx(1.0)
    assert trajectory.snapshots == [1.0]  # held slot never snapshots
    # ... and never folds its variances into the inner-MC allocation either: the split follows the
    # COMMITTED sigma, so a rolled-back attempt's measurement is simply overwritten
    assert stepper.bath.commits == 1


def test_consecutive_holds_exhaust_max_holds_and_stop_gracefully():
    # A march stuck at one slot (max_holds+1 consecutive held/rolled-back yields) stops gracefully:
    # it logs MARCH INCOMPLETE and returns the partial trajectory instead of raising.
    stepper = FakeStepper([_rec(False, "stall", reason="diverged") for _ in range(20)])
    controller = FakeFixedController(dlogx=1.0)
    trajectory = FakeTrajectory()
    march = run_march(
        stepper,
        controller,
        trajectory,
        _ev(max_holds=2),
        logx0=0.0,
        logx_max=1.0,
        condition0=None,
        telemetry=None,
    )
    held = 0
    for _logx_new, _dlogx, last, _slot in march:  # exhausts cleanly, no raise
        assert last["rolled_back"] is True
        held += 1
    assert held == 3  # max_holds+1 held yields, then the generator returns


def test_degenerate_proposal_stops_gracefully():
    # A DegenerateProposalError from the sampler mid-step is un-steppable (resampling can't help);
    # the march stops gracefully after the already-committed slots instead of crashing the run.
    from beans.particle import DegenerateProposalError

    class _RaisingStepper(FakeStepper):
        def run_step(self, logx, logx_new, **kw):
            if self.calls == 0:
                self.calls += 1
                return _rec(True, "healthy")  # first slot commits
            raise DegenerateProposalError("acceptance ~0")  # second slot: proposal collapsed

    stepper = _RaisingStepper([])
    controller = FakeFixedController(dlogx=0.4)
    trajectory = FakeTrajectory()
    march = run_march(
        stepper,
        controller,
        trajectory,
        _ev(),
        logx0=0.0,
        logx_max=1.0,
        condition0=None,
        telemetry=None,
    )
    yields = list(march)  # must not raise
    assert len(yields) == 1  # only the committed slot; the degenerate slot ends the generator
    assert yields[0][2]["flag"] == "healthy"


def test_fixed_control_exhausts_retries_and_holds():
    stepper = FakeStepper([_rec(False, "cap", reason="max-iters") for _ in range(5)])
    controller = FakeFixedController(dlogx=1.0)
    (logx_new, dlogx, last, slot), _traj = _run_one_slot(stepper, controller, _ev(max_retries=4))
    assert stepper.calls == 5  # the attempt plus max_retries resamples
    assert slot.held is True
    assert last["flag"] == "cap"


def test_pi_shrinks_away_from_floor():
    stepper = FakeStepper(
        [
            _rec(False, "stall", reason="diverged"),
            _rec(False, "stall", reason="diverged"),
            _rec(True, "healthy"),
        ]
    )
    controller = FakePIController(dlogx=1.0, dlogx_floor=0.01)
    (logx_new, dlogx, last, slot), _traj = _run_one_slot(
        stepper, controller, _ev(step_control="pi")
    )
    assert controller.on_reject_calls == 2  # both retries shrank
    assert controller.dlogx == pytest.approx(1.0 * 0.5 * 0.5)


def test_pi_resamples_once_at_floor_without_on_reject():
    stepper = FakeStepper([_rec(False, "stall", reason="diverged"), _rec(True, "healthy")])
    controller = FakePIController(dlogx=0.01, dlogx_floor=0.01)  # already at floor
    (logx_new, dlogx, last, slot), _traj = _run_one_slot(
        stepper, controller, _ev(step_control="pi")
    )
    assert controller.on_reject_calls == 0  # at the floor, the retry resamples instead of shrinking
    assert controller.dlogx == pytest.approx(0.01)  # untouched by the resample


def test_accuracy_gate_at_the_floor_commits_without_retrying():
    # reason="err" at dlogx_floor: shrinking is impossible and a resample cannot move a
    # curvature-dominated err, so the slot floor-commits instead of burning the retry budget
    stepper = FakeStepper([_rec(False, "healthy", reason="err"), _rec(True, "healthy")])
    controller = FakePIController(dlogx=0.01, dlogx_floor=0.01)  # already at floor
    (_logx_new, _dlogx, last, slot), _traj = _run_one_slot(
        stepper, controller, _ev(step_control="pi")
    )
    assert stepper.calls == 1  # no second attempt
    assert controller.on_reject_calls == 0
    assert not slot.held and slot.floor  # committed, flagged as missing the tolerance
    assert last["reason"] == "err"


def test_select_bias_commit_case():
    # select_bias = sum over rejected attempts of (rejected_inj - committed_inj)
    rejected = (1.0, 0.1, 2.0, 0.2)
    final = (0.5, 0.05, 1.0, 0.1)
    stepper = FakeStepper(
        [
            _rec(False, "stall", reason="diverged", inj=rejected),
            _rec(True, "healthy", inj=final),
        ]
    )
    controller = FakeFixedController(dlogx=1.0)
    tel = Telemetry(1)
    _run_one_slot(stepper, controller, _ev(), telemetry=tel)
    assert tel.current("select_bias_n") == pytest.approx(0.5)  # 1.0 - 0.5
    assert tel.current("select_bias_E") == pytest.approx(1.0)  # 2.0 - 1.0


def test_select_bias_hold_case():
    rejected = (1.0, 0.1, 2.0, 0.2)
    stepper = FakeStepper([_rec(False, "cap", reason="max-iters", inj=rejected) for _ in range(2)])
    controller = FakeFixedController(dlogx=1.0)
    tel = Telemetry(1)
    _run_one_slot(stepper, controller, _ev(max_retries=1), telemetry=tel)
    # mid-loop retried attempt + terminal held attempt both contribute (replacement = null move)
    assert tel.current("select_bias_n") == pytest.approx(2.0)  # 1.0 + 1.0
    assert tel.current("select_bias_E") == pytest.approx(4.0)  # 2.0 + 2.0


def test_select_bias_zero_without_inj():
    stepper = FakeStepper([_rec(False, "cap", reason="max-iters"), _rec(True, "healthy")])
    controller = FakeFixedController(dlogx=1.0)
    tel = Telemetry(1)
    _run_one_slot(stepper, controller, _ev(), telemetry=tel)
    assert tel.current("select_bias_n") == 0.0 and tel.current("select_bias_E") == 0.0


def test_telemetry_none_default_never_crashes():
    stepper = FakeStepper([_rec(False, "stall", reason="diverged"), _rec(True, "healthy")])
    controller = FakeFixedController(dlogx=1.0)
    (logx_new, dlogx, last, slot), _traj = _run_one_slot(stepper, controller, _ev())
    assert last["converged"] is True


def test_retry_and_held_telemetry_recorded():
    tel = Telemetry(1)
    stepper = FakeStepper(
        [_rec(False, "cap", reason="max-iters"), _rec(False, "cap", reason="max-iters")]
    )
    controller = FakeFixedController(dlogx=1.0)
    _run_one_slot(stepper, controller, _ev(max_retries=1), telemetry=tel)
    assert tel.current("n_retry_resample") == 1
    assert tel.current("held") is True
    assert tel.current("wall_dt") >= 0.0


def test_slot_reports_a_floor_commit():
    # converged=False, flag=healthy, no cfl -> commits at the floor (not held); reason=None so
    # max_retries=0 means the loop breaks immediately without a retry attempt.
    stepper = FakeStepper([_rec(False, "healthy")])
    controller = FakeFixedController(dlogx=1.0)
    (logx_new, dlogx, last, slot), _traj = _run_one_slot(stepper, controller, _ev(max_retries=0))
    assert slot.held is False
    assert slot.floor == 1


def test_solution_history_carry_pairs_correctly_through_commit_hold_commit():
    """The 2-deep (old_solution, old_solution2)/(dlogx_prev, dlogx_prev2) carry shifts by one slot
    on each commit; attempts within a held (rolled-back) slot see the carry from the last commit
    unchanged, and only the commit that finally ends the held slot shifts it again."""
    stepper = FakeStepper(
        [
            _rec(True, "healthy", solution_carry="SA"),  # slot A commits
            _rec(True, "healthy", solution_carry="SB"),  # slot B commits
            _rec(False, "stall", reason="diverged"),  # slot C: attempt
            _rec(False, "stall", reason="diverged"),  # slot C: its 1 stall resample -> held
            _rec(True, "healthy", solution_carry="SC"),  # slot C: in-place retry commits
            _rec(True, "healthy", solution_carry="SD"),  # slot D commits
        ]
    )
    controller = FakeFixedController(dlogx=0.3)
    trajectory = FakeTrajectory()
    march = run_march(
        stepper,
        controller,
        trajectory,
        _ev(),
        logx0=0.0,
        logx_max=1.2,
        condition0=None,
        telemetry=None,
    )
    list(march)  # drain: 4 commits + 1 held yield

    def _check(i, solutions, dlogxs):
        kw = stepper.call_kwargs[i]
        assert kw["old_solutions"] == solutions
        for got, want in zip(kw["dlogx_prevs"], dlogxs, strict=True):
            assert got == want if want is None else got == pytest.approx(want)

    _check(0, [None, None], [None, None])  # slot A: no history yet
    _check(1, ["SA", None], [0.3, None])  # slot B: one commit behind
    _check(2, ["SB", "SA"], [0.3, 0.3])  # slot C attempt: two commits behind
    _check(3, ["SB", "SA"], [0.3, 0.3])  # slot C resample retry: hold must not touch the carry
    _check(
        4, ["SB", "SA"], [0.3, 0.3]
    )  # slot C in-place retry that finally commits: still unchanged
    _check(5, ["SC", "SB"], [0.3, 0.3])  # slot D: shifted only by the commit that ended slot C


def test_yield_shape_and_field_names():
    stepper = FakeStepper([_rec(True, "healthy")])
    controller = FakeFixedController(dlogx=1.0)
    (logx_new, dlogx, last, slot), _traj = _run_one_slot(stepper, controller, _ev())
    assert slot._fields == ("held", "floor")
    assert slot.held is False


class _Logger:
    def __init__(self):
        self.infos = []
        self.warnings = []

    def info(self, msg, *a, **k):
        self.infos.append(msg)

    def warning(self, msg, *a, **k):
        self.warnings.append(msg)


def _slot(**step):
    tel = Telemetry(1)
    tel.begin_step()
    for k, v in step.items():
        tel.rec(k, v)
    return tel


def test_log_step_converged_logs_info():
    logger = _Logger()
    tel = _slot(flag="healthy", n_over_n0=1.0, e_over_e0=1.0)
    log_step(logger, tel, "t=1", {"converged": True, "flag": "healthy", "reason": None})
    assert len(logger.infos) == 1 and logger.infos[0].startswith("t=1 ")
    assert logger.warnings == []


def test_log_step_held_logs_warning():
    logger = _Logger()
    tel = _slot(flag="cap", reason="max-iters", n_over_n0=1.0, e_over_e0=1.0)
    last = {"converged": False, "rolled_back": True, "flag": "cap", "reason": "max-iters"}
    log_step(logger, tel, "t=1", last)
    assert logger.infos == []
    assert "[cap/max-iters]" in logger.warnings[0]  # the bracket comes from step_line
    assert logger.warnings[0].endswith("-- HELD")


def test_log_step_floor_commit_logs_info():
    logger = _Logger()
    tel = _slot(flag="healthy", reason="plateau", n_over_n0=1.0, e_over_e0=1.0)
    last = {
        "converged": False,
        "rolled_back": False,
        "flag": "healthy",
        "reason": "plateau",
        "err": 1.4,
    }
    log_step(logger, tel, "t=1", last, tol=1.0)
    assert logger.warnings == []
    assert "[healthy/plateau]" in logger.infos[0]  # the bracket comes from step_line
    assert logger.infos[0].endswith("-- FLOOR-COMMIT err=1.4>tol=1")


def test_log_step_pin_skip_warning():
    logger = _Logger()
    tel = _slot(flag="healthy", n_over_n0=1.0, e_over_e0=1.0)
    last = {"converged": True, "flag": "healthy", "reason": None, "pin_skipped": True}
    log_step(logger, tel, "t=1", last)
    assert logger.warnings == ["[event] pin-skip species=0 (no leverage)"]


class _GateExp:
    def __init__(self, gate_tol=0.1, gate_strict=True, gate_retries=2):
        self.cfg = _Cfg(
            pretrain=_Cfg(gate_tol=gate_tol, gate_strict=gate_strict, gate_retries=gate_retries)
        )
        self.scheduler_resets = 0

    def _init_scheduler(self, reset=False):
        self.scheduler_resets += reset


def _gate_evaluate(rels):
    it = iter(rels)

    def evaluate():
        rel = next(it)
        return rel, f"gate rel={rel}"

    return evaluate


def test_pretrain_gate_retry_melts_a_convergence_miss():
    exp = _GateExp()
    retrains = []
    enforce_pretrain_gate(
        exp, _gate_evaluate([0.5, 0.05]), lambda: retrains.append(1), fail_hint="bad IC"
    )
    assert len(retrains) == 1
    assert exp.scheduler_resets == 1  # every retry path gets a fresh lr schedule
    assert exp.pretrain_gate_passed is True
    assert exp.pretrain_gate_rel == pytest.approx(0.05)


def test_pretrain_gate_strict_raises_after_exhausted_retries():
    exp = _GateExp(gate_retries=2)
    retrains = []
    with pytest.raises(RuntimeError, match="bad IC"):
        enforce_pretrain_gate(
            exp, _gate_evaluate([0.5, 0.5, 0.5]), lambda: retrains.append(1), fail_hint="bad IC"
        )
    assert len(retrains) == 2
    assert exp.pretrain_gate_passed is False


def test_pretrain_gate_non_strict_warns_and_returns():
    exp = _GateExp(gate_strict=False, gate_retries=0)
    enforce_pretrain_gate(exp, _gate_evaluate([0.5]), lambda: None, fail_hint="bad IC")
    assert exp.pretrain_gate_passed is False
    assert exp.pretrain_gate_rel == pytest.approx(0.5)


def test_committed_clock_held_slot_uses_the_prior_position():
    assert committed_clock(5.0, 2.0, held_slot=True) == pytest.approx(3.0)


def test_committed_clock_committed_slot_uses_the_new_position():
    assert committed_clock(5.0, 2.0, held_slot=False) == pytest.approx(5.0)


class _FakeParticle:
    def __init__(self, unsupported=False):
        self.unsupported = unsupported
        self.seeds = []

    def reinit_generator_params(self, sub_seed):
        if self.unsupported:
            raise NotImplementedError
        self.seeds.append(sub_seed)


def test_reinit_pretrain_particles_seeds_each_particle_distinctly():
    exp = _Cfg(rank=0, cfg=_Cfg(seed=7), particles=[_FakeParticle(), _FakeParticle()])
    reinit_pretrain_particles(exp, attempt=1)
    assert exp.particles[0].seeds == [7 + 10_000]
    assert exp.particles[1].seeds == [7 + 10_000 + 97]


def test_reinit_pretrain_particles_skips_unsupported_particles():
    # AbstractParticle.reinit_generator_params raises NotImplementedError; the retry treats that as
    # "nothing to redraw" rather than a failure
    class _NoReinit:
        def reinit_generator_params(self, sub_seed=None):
            raise NotImplementedError

    exp = _Cfg(rank=0, cfg=_Cfg(seed=7), particles=[_NoReinit(), _FakeParticle(unsupported=True)])
    reinit_pretrain_particles(exp, attempt=1)  # neither particle raises out of this call


def test_pretrain_gate_default_retrain_reinits_particles_when_flagged(monkeypatch):
    import experiments.utils as utils_module

    calls = []
    monkeypatch.setattr(utils_module.BaseExperiment, "train", lambda self: calls.append(self))

    exp = _Cfg(
        rank=0,
        cfg=_Cfg(
            seed=7,
            pretrain=_Cfg(gate_tol=0.1, gate_strict=True, gate_retries=1, reinit_on_retry=True),
        ),
        particles=[_FakeParticle()],
        _init_scheduler=lambda reset=False: None,  # the retry re-creates the lr schedule
    )
    enforce_pretrain_gate(exp, _gate_evaluate([0.5, 0.05]), fail_hint="bad IC")
    assert calls == [exp]
    assert exp.particles[0].seeds == [7 + 10_000]  # attempt=1, particle index 0


def test_pretrain_gate_default_retrain_skips_reinit_when_off(monkeypatch):
    import experiments.utils as utils_module

    monkeypatch.setattr(utils_module.BaseExperiment, "train", lambda self: None)

    exp = _Cfg(
        rank=0,
        cfg=_Cfg(
            seed=7,
            pretrain=_Cfg(gate_tol=0.1, gate_strict=True, gate_retries=1, reinit_on_retry=False),
        ),
        particles=[_FakeParticle()],
        _init_scheduler=lambda reset=False: None,
    )
    enforce_pretrain_gate(exp, _gate_evaluate([0.5, 0.05]), fail_hint="bad IC")
    assert exp.particles[0].seeds == []


# --------------------------------------------------------------------------- madnis_pretrain (B1)


class _StepperStub:
    """The attributes madnis_pretrain reads off ODEStepper (it deliberately mirrors run_step's
    per-iteration preparation instead of importing the stepper)."""

    def __init__(self, particles, bath, condition_dim=0):
        self.particles = particles
        self._extra_particles = []
        self.ips = list(range(len(particles)))
        self.tel = Telemetry(len(particles))
        self.condition_dim = condition_dim

    @staticmethod
    def _draw_outer(particle, nsamples):
        return particle.sample(nsamples)[0]

    def _condition(
        self, n
    ):  # ODEStepper._condition: the step's control points (condition0 without a prior)
        import torch

        return torch.zeros(n, self.condition_dim)


def _madnis_cfg(**pretrain):
    import torch
    from omegaconf import OmegaConf

    from tests.beans.test_madnis_sampling import MADNIS_CFG
    from tests.beans.test_madnis_training import TRAIN_CFG

    torch.set_default_dtype(torch.float64)
    base = dict(
        enabled=True,
        iterations=3,
        batchsize=4,
        nsamples=8,
        train_fraction=0.5,
        plateau_patience=50,
        plateau_tol=0.02,
        warn_ratio=0.9,
    )
    base.update(pretrain)
    madnis = OmegaConf.merge(MADNIS_CFG, {"training": TRAIN_CFG, "pretrain": base})
    return OmegaConf.create({"collision": {"madnis": madnis}})


def _pretrain_fixture(cfg):
    import torch

    from tests.beans.test_madnis_sampling import _learned_particle, _MadnisMockBath

    particle = _learned_particle(mass=1.0, is_boson=True)
    bath = _MadnisMockBath([particle], (0, 0), (0, 0, 0), madnis=cfg.collision.madnis)
    return _StepperStub([particle], bath), bath, torch.zeros(1, 0)


def test_madnis_pretrain_trains_and_records_curves():
    from experiments.utils import madnis_pretrain
    from tests.beans.test_madnis_training import TRAIN_CFG

    cfg = _madnis_cfg()
    stepper, bath, condition0 = _pretrain_fixture(cfg)
    out = madnis_pretrain(stepper, bath, cfg, logx0=0.0, condition0=condition0)
    assert out["iterations"] == 3
    assert len(stepper.tel.get_aux("madnis_pretrain_loss_pre")) == 3
    assert len(out["std_ratio"]) == 1
    # the pretrain's train_fraction override is restored for the march that follows
    assert bath.process_list[0]._flow_trainer.train_fraction == TRAIN_CFG["train_fraction"]


def test_madnis_pretrain_is_a_noop_when_disabled():
    from experiments.utils import madnis_pretrain

    cfg = _madnis_cfg(enabled=False)
    stepper, bath, condition0 = _pretrain_fixture(cfg)
    assert madnis_pretrain(stepper, bath, cfg, logx0=0.0, condition0=condition0) is None
    assert bath.process_list[0]._flow_fwd is None  # not even built


def test_plateaued_predicate():
    from experiments.utils import _plateaued

    flat = [1.0] * 80
    assert _plateaued(flat, patience=50, tol=0.02)
    assert not _plateaued(list(range(80, 0, -1)), patience=50, tol=0.02)
    assert not _plateaued(flat[:60], patience=50, tol=0.02)  # not enough history yet
