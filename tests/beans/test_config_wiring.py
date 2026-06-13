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


def test_num_rho_present_in_composed_config():
    """The field exists in the composed detbal particle config (not just the code default)."""
    cfg = _compose("detbal")
    assert "num_rho" in cfg.particle0
    assert cfg.particle0.num_rho == 0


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


def test_force_mlp_present_and_default_false():
    """force_mlp exists in the composed detbal particle config and defaults off."""
    cfg = _compose("detbal")
    assert "force_mlp" in cfg.particle0
    assert cfg.particle0.force_mlp is False


def test_direct_params_has_eta_channel():
    """The detbal _DirectParams param carries a leading eta-correction channel (3*n_dist + 1): the fit
    targets y^2*f and trains eta."""
    from beans.particle import _DirectParams

    cfg = _compose("detbal")
    particle = instantiate(cfg.particle0)
    assert isinstance(particle.net, _DirectParams)
    n_dist = cfg.particle0.generator_kwargs.n_dist
    assert particle.net.generator_params.shape == (3 * n_dist + 1,)


def test_force_mlp_override_builds_net_at_num_rho0():
    """force_mlp=true is config-reachable: an MLP head is built at num_rho=0 with in_channels=0"""
    from beans.mlp import MLP

    cfg = _compose("detbal", overrides=["particle0.force_mlp=true"])
    particle = instantiate(cfg.particle0)
    assert particle.num_rho == 0 and particle.force_mlp is True
    assert isinstance(particle.net, MLP)
    assert particle.net._in_channels == 0
    assert not hasattr(particle, "generator_params")
