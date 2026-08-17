"""The pretrain-gate verdict/retry, particle reinit, and the MadNIS flow pretrain.
Fakes and small real-flow fixtures only, per the standing no-heavy-e2e preference."""

import pytest

from beans.telemetry import Telemetry
from experiments.pretrain import (
    _plateaued,
    enforce_pretrain_gate,
    madnis_pretrain,
    reinit_pretrain_particles,
)


class _Cfg(dict):
    """Minimal stand-in for an OmegaConf node: attribute access + .get(...)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None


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
    import experiments.pretrain as pretrain_module

    calls = []
    monkeypatch.setattr(pretrain_module.BaseExperiment, "train", lambda self: calls.append(self))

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
    import experiments.pretrain as pretrain_module

    monkeypatch.setattr(pretrain_module.BaseExperiment, "train", lambda self: None)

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
    from omegaconf import OmegaConf

    from tests.beans.conftest import MADNIS_CFG
    from tests.beans.test_madnis_training import TRAIN_CFG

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

    from tests.beans.conftest import madnis_bath
    from tests.conftest import direct_particle

    particle = direct_particle(mass=1.0, is_boson=True)
    bath = madnis_bath([particle], (0, 0), (0, 0, 0), madnis=cfg.collision.madnis)
    return _StepperStub([particle], bath), bath, torch.zeros(1, 0)


def test_madnis_pretrain_trains_and_records_curves():
    from tests.beans.test_madnis_training import TRAIN_CFG

    cfg = _madnis_cfg()
    stepper, bath, condition0 = _pretrain_fixture(cfg)
    out = madnis_pretrain(stepper, bath, cfg, logx0=0.0, condition0=condition0)
    assert out["iterations"] == 3
    assert len(stepper.tel.get_aux("madnis_pretrain_loss_pre")) == 3
    assert len(out["std_ratio"]) == 1
    # the pretrain's train_fraction override is restored for the march that follows
    assert bath.process_list[0].madnis.trainer.train_fraction == TRAIN_CFG["train_fraction"]


def test_madnis_pretrain_is_a_noop_when_disabled():
    cfg = _madnis_cfg(enabled=False)
    stepper, bath, condition0 = _pretrain_fixture(cfg)
    assert madnis_pretrain(stepper, bath, cfg, logx0=0.0, condition0=condition0) is None
    assert bath.process_list[0].madnis is None  # not even built


def test_plateaued_predicate():
    flat = [1.0] * 80
    assert _plateaued(flat, patience=50, tol=0.02)
    assert not _plateaued(list(range(80, 0, -1)), patience=50, tol=0.02)
    assert not _plateaued(flat[:60], patience=50, tol=0.02)  # not enough history yet
