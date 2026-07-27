from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "config")


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def _compose(name, overrides=None):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name=name, overrides=overrides or [])


def test_default_config_fields_present():
    """num_rho/force_mlp exist in the composed detbal particle config (not just code defaults)
    and default to the direct-parameter, non-MLP wiring."""
    cfg = _compose("detbal")
    assert "num_rho" in cfg.particle0 and cfg.particle0.num_rho == 0
    assert "force_mlp" in cfg.particle0 and cfg.particle0.force_mlp is False


def test_detbal_default_is_direct_parameter():
    """Wired num_rho=0 (force_mlp=False) -> _DirectParams wrapper (the detbal natgrad-efficient head)."""
    from beans.particle import _DirectParams

    cfg = _compose("detbal")
    particle = instantiate(cfg.particle0)
    assert particle.num_rho == 0
    assert isinstance(particle.net, _DirectParams)


def test_num_rho_override_builds_mlp():
    """num_rho>0 is config-reachable: an override selects the MLP-head branch."""
    cfg = _compose("detbal", overrides=["particle0.num_rho=2"])
    particle = instantiate(cfg.particle0)
    assert particle.num_rho == 2
    assert particle.net is not None


def test_direct_params_trains_eta_via_corr():
    """The detbal _DirectParams param is exactly the (3*n_dist,) Gamma-mixture buffer: corr (the
    eta-training DOF, log_norm(params) - log(n_dist)) is derived from the logits, not a separate
    leading channel -- the fit still targets y^2*f and trains eta through the same params."""
    from beans.particle import _DirectParams

    cfg = _compose("detbal")
    particle = instantiate(cfg.particle0)
    assert isinstance(particle.net, _DirectParams)
    n_dist = cfg.particle0.generator_kwargs.n_dist
    assert particle.net.generator_params.shape == (3 * n_dist,)


def test_accumulate_batchsize_and_jump_guard_removed():
    """accumulate_batchsize (redundant with batchsize) and the jump_guard block are both removed:
    neither key survives in any composed config."""
    base = _compose("phi4_1_base")
    assert "accumulate_batchsize" not in base.training
    assert "pool" not in base.training
    assert "jump_guard" not in base.evolution

    best = _compose("best_2to2")
    assert "accumulate_batchsize" not in best.training
    assert best.training.batchsize == 2000
    assert "jump_guard" not in best.evolution


def test_collision_npz_dir_off_by_default_on_for_the_paper_config():
    """Only best_2to2_collision exports the paper npz files; a plain best_2to2 march must not
    write into paper/."""
    assert _compose("best_2to2").evaluation.collision_npz_dir is None
    collision = _compose("best_2to2_collision")
    assert collision.evaluation.collision_npz_dir == "paper"
    assert collision.evaluation.nsamples_collision


def test_force_mlp_override_builds_net_at_num_rho0():
    """force_mlp=true is config-reachable: an MLP head is built at num_rho=0 with in_channels=0"""
    from beans.mlp import MLP

    cfg = _compose("detbal", overrides=["particle0.force_mlp=true"])
    particle = instantiate(cfg.particle0)
    assert particle.num_rho == 0 and particle.force_mlp is True
    assert isinstance(particle.net, MLP)
    assert particle.net._in_channels == 0
    assert not hasattr(particle, "generator_params")
