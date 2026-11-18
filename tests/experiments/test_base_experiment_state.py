"""_save_state / _load_warm_state round-trip on hand-written snapshots."""

import torch
from omegaconf import OmegaConf

from beans.ode import ParameterTrajectory
from experiments.base_experiment import BaseExperiment
from tests.conftest import direct_particle


class _Experiment(BaseExperiment):
    _MARCH_REF_ATTRS = ("n_start", "e_start")


def _cfg(run_dir, **kw):
    base = dict(
        save=True,
        save_source=False,
        save_trajectory=True,
        warm_start_idx=0,
        run_idx=0,
        run_dir=str(run_dir),
        train=False,
    )
    base.update(kw)
    return OmegaConf.create(base)


def _built(cfg, warm_start):
    exp = _Experiment(cfg)
    exp.warm_start = warm_start
    exp.particles = torch.nn.ModuleList([direct_particle(n_dist=5)])
    exp.optimizer = torch.optim.SGD(exp.particles.parameters(), lr=0.1)
    exp.scheduler = None
    exp.trajectory = ParameterTrajectory(
        exp.particles, particles=list(exp.particles), condition=torch.zeros(1, 0)
    )
    return exp


def _trained(cfg, logxs=(0.0, 1.0, 2.0)):
    exp = _built(cfg, warm_start=False)
    params = exp.particles[0].net.generator_params
    for logx in logxs:
        with torch.no_grad():
            params.copy_(torch.full_like(params, logx))
        exp.trajectory.snapshot(logx)
    exp.n_start, exp.e_start = 1.25, 3.5
    return exp


def test_trajectory_and_refs_survive_warm_start(tmp_path):
    torch.manual_seed(0)
    (tmp_path / "states").mkdir()
    cfg = _cfg(tmp_path)

    saved = _trained(cfg)
    saved._save_state()

    loaded = _built(cfg, warm_start=True)
    loaded._load_warm_state()

    assert loaded.trajectory.logxs == saved.trajectory.logxs
    for logx in saved.trajectory.logxs:
        torch.testing.assert_close(
            loaded.trajectory.params.snaps[logx]["0.net.generator_params"],
            saved.trajectory.params.snaps[logx]["0.net.generator_params"],
            rtol=0,
            atol=0,
        )
    assert (loaded.n_start, loaded.e_start) == (1.25, 3.5)

    assert loaded.trajectory.restore_nearest(0.9) == 1.0
    params = loaded.particles[0].net.generator_params
    torch.testing.assert_close(params, torch.full_like(params, 1.0), rtol=0, atol=0)


def test_remarch_starts_with_empty_trajectory(tmp_path):
    """restore_nearest has no provenance check, so stale snapshots could leak into a rollback."""
    torch.manual_seed(0)
    (tmp_path / "states").mkdir()
    _trained(_cfg(tmp_path))._save_state()

    remarched = _built(_cfg(tmp_path, train=True), warm_start=True)
    remarched._load_warm_state()
    assert remarched.trajectory.logxs == []
    assert (remarched.n_start, remarched.e_start) == (1.25, 3.5)


def test_save_trajectory_false_omits_snapshots(tmp_path):
    torch.manual_seed(0)
    (tmp_path / "states").mkdir()

    _trained(_cfg(tmp_path, save_trajectory=False))._save_state()
    state = torch.load(tmp_path / "states" / "state_run0.pt", weights_only=False)
    assert state["trajectory"] is None
    assert state["march_refs"] == {"n_start": 1.25, "e_start": 3.5}

    _built(_cfg(tmp_path), warm_start=False)._save_state()  # never marched
    state = torch.load(tmp_path / "states" / "state_run0.pt", weights_only=False)
    assert state["trajectory"] == {"snaps": {}, "flow_snaps": {}}
    assert state["march_refs"] == {"n_start": None, "e_start": None}
