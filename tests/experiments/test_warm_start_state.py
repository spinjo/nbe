"""_save_state / _load_warm_state round-trip. Snapshots are written by hand, no march."""

import torch
from omegaconf import OmegaConf

from beans.ode import ParameterTrajectory
from beans.particle import LearnedParticle
from experiments.base_experiment import BaseExperiment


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
        train=False,  # the replay path; train=True re-marches and must NOT inherit the snapshots
    )
    base.update(kw)
    return OmegaConf.create(base)


def _particle():
    return LearnedParticle(
        condition_dim=0,
        mass=0.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(
            n_dist=5, conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32
        ),
    )


def _built(cfg, warm_start):
    """A BaseExperiment carrying just what _save_state / _load_warm_state touch."""
    exp = _Experiment(cfg)
    exp.warm_start = warm_start
    exp.particles = torch.nn.ModuleList([_particle()])
    exp.optimizer = torch.optim.SGD(exp.particles.parameters(), lr=0.1)
    exp.scheduler = None
    exp.trajectory = ParameterTrajectory(exp.particles, particles=list(exp.particles))
    return exp


def _trained(cfg, logxs=(0.0, 1.0, 2.0)):
    """A finished run: one snapshot per committed step, plus the reference scalars."""
    exp = _built(cfg, warm_start=False)
    params = exp.particles[0].net.generator_params
    for logx in logxs:
        with torch.no_grad():
            params.copy_(torch.full_like(params, logx))
        exp.trajectory.snapshot(logx)
    exp.n_start, exp.e_start = 1.25, 3.5
    return exp


def test_trajectory_and_refs_survive_a_warm_start(tmp_path):
    torch.set_default_dtype(torch.float64)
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
            loaded.trajectory._snaps[logx]["0.net.generator_params"],
            saved.trajectory._snaps[logx]["0.net.generator_params"],
            rtol=0,
            atol=0,
        )
    assert (loaded.n_start, loaded.e_start) == (1.25, 3.5)

    # the replay path evaluate() uses
    condition = torch.zeros(1, 0)
    assert loaded.trajectory.restore_nearest(0.9, condition) == 1.0
    params = loaded.particles[0].net.generator_params
    torch.testing.assert_close(params, torch.full_like(params, 1.0), rtol=0, atol=0)

    # a re-marching run starts with an empty trajectory: run 0's snapshots would interleave with
    # run 1's by logx, and restore_nearest has no provenance check
    remarched = _built(_cfg(tmp_path, train=True), warm_start=True)
    remarched._load_warm_state()
    assert remarched.trajectory.logxs == []
    assert (remarched.n_start, remarched.e_start) == (1.25, 3.5)


def test_save_trajectory_false_omits_the_snapshots(tmp_path):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    (tmp_path / "states").mkdir()
    cfg = _cfg(tmp_path, save_trajectory=False)

    _trained(cfg)._save_state()
    state = torch.load(tmp_path / "states" / "state_run0.pt", weights_only=False)
    assert state["trajectory"] is None
    assert state["march_refs"] == {"n_start": 1.25, "e_start": 3.5}


def test_pre_trajectory_checkpoints_still_load(tmp_path):
    """Older state files carry neither the trajectory nor the refs."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    (tmp_path / "states").mkdir()
    cfg = _cfg(tmp_path)

    legacy = _trained(cfg)
    torch.save(
        {
            "particles": legacy.particles.state_dict(),
            "optimizer": legacy.optimizer.state_dict(),
            "scheduler": None,
            "madnis_flows": {},
        },
        tmp_path / "states" / "state_run0.pt",
    )

    loaded = _built(cfg, warm_start=True)
    loaded._load_warm_state()
    assert loaded.trajectory.logxs == []
    assert getattr(loaded, "n_start", None) is None


def test_refs_default_to_none_when_the_march_never_set_them(tmp_path):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    (tmp_path / "states").mkdir()
    cfg = _cfg(tmp_path)

    _built(cfg, warm_start=False)._save_state()  # never marched
    state = torch.load(tmp_path / "states" / "state_run0.pt", weights_only=False)
    assert state["march_refs"] == {"n_start": None, "e_start": None}
    assert state["trajectory"] == {"snaps": {}}
