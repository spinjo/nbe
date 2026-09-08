"""The pretrain-gate verdict/retry, particle reinit, and the MadNIS flow pretrain, on fakes."""

import types

import pytest
from omegaconf import OmegaConf

from beans.telemetry import Telemetry
from experiments.pretrain import (
    _plateaued,
    enforce_pretrain_gate,
    madnis_pretrain,
    reinit_pretrain_particles,
)


class _GateExp:
    def __init__(self, gate_tol=0.1, gate_strict=True, gate_retries=2):
        self.cfg = OmegaConf.create(
            {
                "pretrain": {
                    "gate_tol": gate_tol,
                    "gate_strict": gate_strict,
                    "gate_retries": gate_retries,
                    "reinit_on_retry": False,
                }
            }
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
    """A retry that passes the gate leaves the run marching, with a fresh lr schedule."""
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
    """A strict gate that never passes raises once the retries are spent."""
    exp = _GateExp(gate_retries=2)
    retrains = []
    with pytest.raises(RuntimeError, match="bad IC"):
        enforce_pretrain_gate(
            exp, _gate_evaluate([0.5, 0.5, 0.5]), lambda: retrains.append(1), fail_hint="bad IC"
        )
    assert len(retrains) == 2
    assert exp.pretrain_gate_passed is False


def test_pretrain_gate_non_strict_warns_and_returns():
    """A non-strict gate records the failed verdict and marches on."""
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
    """Each particle is redrawn from its own sub-seed, the same one on every call for an attempt."""
    exp = types.SimpleNamespace(
        cfg=OmegaConf.create({"seed": 7}), particles=[_FakeParticle(), _FakeParticle()]
    )
    reinit_pretrain_particles(exp, attempt=1)
    reinit_pretrain_particles(exp, attempt=1)
    first, second = (p.seeds for p in exp.particles)
    assert first[0] != second[0]
    assert first == [first[0]] * 2 and second == [second[0]] * 2


def test_reinit_pretrain_particles_skips_unsupported_particles():
    """A particle with no reinit-able generator is skipped, not treated as a failure."""
    exp = types.SimpleNamespace(
        cfg=OmegaConf.create({"seed": 7}), particles=[_FakeParticle(unsupported=True)]
    )
    reinit_pretrain_particles(exp, attempt=1)  # does not raise
    assert exp.particles[0].seeds == []


@pytest.mark.parametrize("reinit", [True, False])
def test_pretrain_gate_default_retrain_reinits_particles_only_when_flagged(monkeypatch, reinit):
    """The default retrain re-runs train(), redrawing the particles only under reinit_on_retry."""
    import experiments.pretrain as pretrain_module

    calls = []
    monkeypatch.setattr(pretrain_module.BaseExperiment, "train", lambda self: calls.append(self))

    exp = types.SimpleNamespace(
        cfg=OmegaConf.create(
            {
                "seed": 7,
                "pretrain": {
                    "gate_tol": 0.1,
                    "gate_strict": True,
                    "gate_retries": 1,
                    "reinit_on_retry": reinit,
                },
            }
        ),
        particles=[_FakeParticle()],
        _init_scheduler=lambda reset=False: None,  # the retry re-creates the lr schedule
    )
    enforce_pretrain_gate(exp, _gate_evaluate([0.5, 0.05]), fail_hint="bad IC")
    assert calls == [exp]
    assert (exp.particles[0].seeds != []) is reinit


# ------------------------------------------------------------------------- madnis_pretrain


class _StepperStub:
    """The attributes madnis_pretrain reads off ODEStepper (it deliberately mirrors run_step's
    per-iteration preparation instead of importing the stepper)."""

    def __init__(self, particles, bath, condition_dim=0):
        self.particles = particles
        self._extra_particles = []
        self.ips = list(range(len(particles)))
        self.tel = Telemetry(len(particles), 100)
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

    from tests.beans.conftest import MADNIS_CFG, TRAIN_CFG

    base = dict(
        enabled=True,
        iterations=3,
        batchsize=4,
        nsamples=8,
        train_nsamples=2,
        plateau_patience=50,
        plateau_tol=0.02,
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
    """The pretrain publishes its curves and meters as telemetry aux, one entry per iteration."""
    from tests.beans.conftest import TRAIN_CFG

    cfg = _madnis_cfg()
    stepper, bath, condition0 = _pretrain_fixture(cfg)
    madnis_pretrain(stepper, bath, cfg, logx0=0.0, condition0=condition0)
    aux = stepper.tel.aux
    assert len(aux["madnis_pretrain_loss_pre"]) == 3
    assert len(aux["madnis_pretrain_ess"]) == 3
    assert len(aux["madnis_pretrain_std_ratio"]) == 1  # one per species
    assert len(aux["madnis_pretrain_wall"]) == 1
    # the pretrain's train_nsamples override is restored for the march that follows
    assert bath.process_list[0].madnis.trainer.train_nsamples == TRAIN_CFG["train_nsamples"]


def test_madnis_pretrain_is_a_noop_when_disabled():
    """With the flow disabled the pretrain returns without building anything."""
    cfg = _madnis_cfg(enabled=False)
    stepper, bath, condition0 = _pretrain_fixture(cfg)
    madnis_pretrain(stepper, bath, cfg, logx0=0.0, condition0=condition0)
    assert bath.process_list[0].madnis is None  # not even built
    assert stepper.tel.aux == {}


def test_plateaued_predicate():
    """The plateau test fires on a flat curve only, and never before it has the history."""
    flat = [1.0] * 80
    assert _plateaued(flat, patience=50, tol=0.02)
    assert not _plateaued(list(range(80, 0, -1)), patience=50, tol=0.02)
    assert not _plateaued(flat[:60], patience=50, tol=0.02)  # not enough history yet
