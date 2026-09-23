"""The pretrain gate's verdict/retry, particle reinit and the MadNIS pretrain."""

import types

import pytest
import torch
from omegaconf import OmegaConf

from experiments.pretrain import enforce_pretrain_gate, madnis_pretrain
from tests.beans.conftest import MADNIS_CFG, madnis_bath
from tests.conftest import direct_particle


class _FakeParticle:
    def __init__(self):
        self.seeds = []

    def reinit_generator_params(self, sub_seed):
        self.seeds.append(sub_seed)


def _gate(rels, retrains, *, reinit_on_retry=False, particles=()):
    pretrain = dict(
        gate_tol=0.1,
        gate_strict=True,
        gate_retries=2,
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
    it = iter(rels)

    def evaluate():
        rel = next(it)
        return rel, f"gate rel={rel}"

    enforce_pretrain_gate(exp, evaluate, lambda: retrains.append(1), fail_hint="bad IC")
    return exp


@pytest.mark.parametrize("rels, passes", [([0.5, 0.05, 0.5], True), ([0.5, 0.5, 0.5], False)])
def test_gate_retries_until_pass_or_raises(rels, passes):
    retrains = []
    if passes:
        exp = _gate(rels, retrains)
        assert len(retrains) == 1 and exp.scheduler_resets == 1  # a fresh lr schedule
        return
    with pytest.raises(RuntimeError, match="bad IC"):
        _gate(rels, retrains)
    assert len(retrains) == 2


@pytest.mark.parametrize("reinit", [True, False])
def test_retries_reinit_particles_only_when_flagged(reinit):
    particles = [_FakeParticle(), _FakeParticle()]
    with pytest.raises(RuntimeError):
        _gate([0.5] * 3, [], reinit_on_retry=reinit, particles=particles)
    first, second = (p.seeds for p in particles)
    if not reinit:
        assert first == second == []
        return
    assert len(first) == len(second) == 2
    assert len({*first, *second}) == 4  # distinct per particle and per attempt


class _StepperStub:
    def __init__(self, particles):
        self.particles = particles
        self.all_particles = list(particles)
        self.ips = list(range(len(particles)))
        self.condition_dim = 0

    @staticmethod
    def draw_outer(particle, nsamples):
        return particle.sample(nsamples)[0]

    def sample_condition(self, n):
        return torch.zeros(n, self.condition_dim)


def test_madnis_pretrain_one_adam_step_per_iteration():
    pretrain = dict(enabled=True, iterations=3, batchsize=4, nsamples=8)
    cfg = OmegaConf.create({"collision": {"madnis": {**MADNIS_CFG, "pretrain": pretrain}}})
    particle = direct_particle(mass=1.0, is_boson=True)
    bath = madnis_bath([particle], (0, 0), (0, 0, 0), madnis=cfg.collision.madnis)
    madnis_pretrain(_StepperStub([particle]), bath, cfg, logx0=0.0)
    optimizer = bath.process_list[0].madnis.optimizer
    assert {int(st["step"]) for st in optimizer.state.values()} == {3}
