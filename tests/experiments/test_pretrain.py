"""The pretrain-gate verdict/retry, particle reinit, and the MadNIS flow pretrain, on fakes."""

import types

import pytest
from omegaconf import OmegaConf

from experiments.pretrain import _plateaued, enforce_pretrain_gate, madnis_pretrain


class _FakeParticle:
    def __init__(self):
        self.seeds = []

    def reinit_generator_params(self, sub_seed):
        self.seeds.append(sub_seed)


def _gate_exp(*, gate_strict=True, gate_retries=2, reinit_on_retry=False, particles=()):
    pretrain = dict(
        gate_tol=0.1,
        gate_strict=gate_strict,
        gate_retries=gate_retries,
        reinit_on_retry=reinit_on_retry,
    )
    exp = types.SimpleNamespace(
        cfg=OmegaConf.create({"seed": 7, "pretrain": pretrain}),
        particles=list(particles),
        scheduler_resets=0,
    )

    def init_scheduler(reset=False):
        exp.scheduler_resets += reset

    exp._init_scheduler = init_scheduler
    return exp


def _gate_evaluate(rels):
    it = iter(rels)

    def evaluate():
        rel = next(it)
        return rel, f"gate rel={rel}"

    return evaluate


def test_pretrain_gate_retry_melts_a_convergence_miss():
    """A retry that passes the gate returns after one retrain, with a fresh lr schedule."""
    exp = _gate_exp()
    retrains = []
    enforce_pretrain_gate(
        exp, _gate_evaluate([0.5, 0.05, 0.5]), lambda: retrains.append(1), fail_hint="bad IC"
    )
    assert len(retrains) == 1
    assert exp.scheduler_resets == 1


def test_pretrain_gate_strict_raises_after_exhausted_retries():
    """A strict gate that never passes raises once the retries are spent."""
    exp = _gate_exp(gate_retries=2)
    retrains = []
    with pytest.raises(RuntimeError, match="bad IC"):
        enforce_pretrain_gate(
            exp, _gate_evaluate([0.5, 0.5, 0.5]), lambda: retrains.append(1), fail_hint="bad IC"
        )
    assert len(retrains) == 2


def test_pretrain_gate_non_strict_warns_and_returns():
    """A non-strict gate marches on after a failed verdict."""
    exp = _gate_exp(gate_strict=False, gate_retries=0)
    enforce_pretrain_gate(exp, _gate_evaluate([0.5]), lambda: None, fail_hint="bad IC")


@pytest.mark.parametrize("reinit", [True, False])
def test_pretrain_gate_reinits_particles_only_when_flagged(reinit):
    """A retry redraws the particles only under reinit_on_retry, from distinct sub-seeds."""
    particles = [_FakeParticle(), _FakeParticle()]
    exp = _gate_exp(gate_retries=2, reinit_on_retry=reinit, particles=particles)
    with pytest.raises(RuntimeError):
        enforce_pretrain_gate(exp, _gate_evaluate([0.5] * 3), lambda: None, fail_hint="bad IC")
    first, second = (p.seeds for p in particles)
    if not reinit:
        assert first == second == []
        return
    assert len(first) == len(second) == 2
    assert len({*first, *second}) == 4  # distinct per particle and per attempt


# ------------------------------------------------------------------------- madnis_pretrain


class _StepperStub:
    """The attributes madnis_pretrain reads off ODEStepper (it deliberately mirrors run_step's
    per-iteration preparation instead of importing the stepper)."""

    def __init__(self, particles, condition_dim=0):
        self.particles = particles
        self.all_particles = list(particles)
        self.ips = list(range(len(particles)))
        self.condition_dim = condition_dim

    @staticmethod
    def draw_outer(particle, nsamples):
        return particle.sample(nsamples)[0]

    def sample_condition(self, n):  # the step's control points (condition0 without a prior)
        import torch

        return torch.zeros(n, self.condition_dim)


def _madnis_cfg(**pretrain):
    from omegaconf import OmegaConf

    from tests.beans.conftest import MADNIS_CFG

    base = dict(
        enabled=True,
        iterations=3,
        batchsize=4,
        nsamples=8,
        plateau_patience=50,
        plateau_tol=0.02,
    )
    base.update(pretrain)
    madnis = {**MADNIS_CFG, "pretrain": base}
    return OmegaConf.create({"collision": {"madnis": madnis}})


def _pretrain_fixture(cfg):
    from tests.beans.conftest import madnis_bath
    from tests.conftest import direct_particle

    particle = direct_particle(mass=1.0, is_boson=True)
    bath = madnis_bath([particle], (0, 0), (0, 0, 0), madnis=cfg.collision.madnis)
    return _StepperStub([particle]), bath


def test_madnis_pretrain_builds_and_trains_the_flow():
    """The pretrain builds the flow and takes one Adam step per iteration."""
    cfg = _madnis_cfg()
    stepper, bath = _pretrain_fixture(cfg)
    madnis_pretrain(stepper, bath, cfg, logx0=0.0)
    optimizer = bath.process_list[0].madnis.optimizer
    assert {int(st["step"]) for st in optimizer.state.values()} == {3}


def test_madnis_pretrain_is_a_noop_when_disabled():
    """With the flow disabled the pretrain returns without building anything."""
    cfg = _madnis_cfg(enabled=False)
    stepper, bath = _pretrain_fixture(cfg)
    madnis_pretrain(stepper, bath, cfg, logx0=0.0)
    assert bath.process_list[0].madnis is None  # not even built


def test_plateaued_predicate():
    """The plateau test fires on a flat curve only, and never before it has the history."""
    flat = [1.0] * 80
    assert _plateaued(flat, patience=50, tol=0.02)
    assert not _plateaued(list(range(80, 0, -1)), patience=50, tol=0.02)
    assert not _plateaued(flat[:60], patience=50, tol=0.02)  # not enough history yet
