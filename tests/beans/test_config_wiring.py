from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

from beans.mlp import MLP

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
    """Only the *_collision configs export the paper npz files; a plain march must not write into
    paper/. The two processes share that directory, so their stems must differ."""
    assert _compose("best_2to2").evaluation.collision_npz_dir is None
    assert _compose("best_2to3").evaluation.collision_npz_dir is None
    collision = _compose("best_2to2_collision")
    assert collision.evaluation.collision_npz_dir == "paper"
    assert collision.evaluation.collision_npz_prefix == "beans_collision"
    assert collision.evaluation.nsamples_collision

    collision3 = _compose("best_2to3_collision")
    assert collision3.exp_type == "best_2to3"  # what makes _eval_collision skip the 2->2 analytic
    assert collision3.evaluation.collision_npz_dir == "paper"
    assert collision3.evaluation.collision_npz_prefix == "beans_collision_2to3"
    assert list(collision3.evaluation.nsamples_collision) == [1000, 10000, 1000000]


def test_march_npz_dir_off_by_default_in_every_neff_config():
    """The march export is opt-in (a scan of 40 arms must not overwrite one paper npz 40 times);
    the stem is shared, so the caller separates arms by directory or by overriding the name."""
    for name in ("neff", "neff_runB", "neff_runC", "neff_emonly", "neff_mixing"):
        cfg = _compose(name)
        assert cfg.evaluation.march_npz_dir is None, name
        assert cfg.evaluation.march_npz_name == "neff_evolution", name


def test_coupling_prior_off_by_default_and_wired_in_the_rho_configs():
    """log_coupling_width is the single on/off knob: 0 in the shipped BEST configs (so the direct
    params head and the unconditional march are unchanged), 1 in the _rho variants, which must also
    carry the companion settings the conditional head needs."""
    base = _compose("best_2to2", overrides=["exp_type=best_2to2"])
    assert base.model.log_coupling_width == 0.0
    assert base.evaluation.num_couplings == 1
    assert base.training.moment_rho_order == 1  # phi_0 == 1: the legacy single-point pin

    rho = _compose("best_2to2_rho", overrides=["exp_type=best_2to2"])
    assert rho.model.log_coupling_width > 0.0
    assert rho.evaluation.num_couplings > 1
    assert rho.evaluation.num_couplings % 2 == 1  # odd -> both grids contain the reference rho=0
    assert rho.training.moment_rho_order > 1
    # the pretrain basin gate must stay ARMED on a multi-hour conditional run
    assert rho.pretrain.gate_val_tol is not None
    # Np >> Ns on an MLP head: the default `naive` solver would form an (Np, Np) matrix
    assert rho.training.natgrad.solver.name == "gram"
    # the 2K x 2K moment Gram needs a looser eigenfilter than the 2x2 (n, <E>) pair
    assert float(rho.training.moment_rcond) < float(base.training.moment_rcond)
    # both keep the paper's window; only the LOW end moves, so the fastest coupling -- whose whole
    # transient is over by t_max/10^w -- is still resolved instead of crossed in one step
    assert rho.evolution.t_max == base.evolution.t_max
    assert rho.evolution.dlogx_min < base.evolution.dlogx_min
    assert rho.evolution.dlogx < base.evolution.dlogx


def test_rho_prior_selects_the_head():
    """The knob reaches the model through LogUniformRho.num_rho (set onto particle0 by the
    experiment's init_physics_pre), so width>0 must give exactly one rho channel."""
    from beans.conditioning import LogUniformRho

    assert LogUniformRho(0.0).num_rho == 0
    assert LogUniformRho(1.0).num_rho == 1
    cfg = _compose("best_2to2_rho", overrides=["exp_type=best_2to2"])
    cfg.particle0.num_rho = LogUniformRho(float(cfg.model.log_coupling_width)).num_rho
    particle = instantiate(cfg.particle0)
    assert particle.num_rho == 1
    assert isinstance(particle.net, MLP) and particle.net._in_channels == 1


def test_force_mlp_override_builds_net_at_num_rho0():
    """force_mlp=true is config-reachable: an MLP head is built at num_rho=0 with in_channels=0"""
    from beans.mlp import MLP

    cfg = _compose("detbal", overrides=["particle0.force_mlp=true"])
    particle = instantiate(cfg.particle0)
    assert particle.num_rho == 0 and particle.force_mlp is True
    assert isinstance(particle.net, MLP)
    assert particle.net._in_channels == 0
    assert not hasattr(particle, "generator_params")


def test_neff_mixing_config_marches_two_states_on_the_default_scheme():
    """V8 surface: the SAME two marched species as the no-mixing Run C (nu_e dofs=2, nu_x dofs=4,
    the latter carrying the mu and tau flavour slots), the closure knobs wired to the bath, and NO
    bdf2 pin -- the off-diagonals are derived, so the relaxation is an ordinary scalar rate and
    CrankNicolson is back on the menu (NEFF_MIXING_PLAN.md §v6.2/v8.1)."""
    cfg = _compose("neff_mixing", overrides=["exp_type=neff_mixing"])
    neff = _compose("neff")
    assert len(cfg.particles.modules) == 2
    assert [cfg.model.neutrino.dofs, cfg.model.neutrino_x.dofs] == [2, 4]  # 3 flavour slots
    assert cfg.bath._target_ == "experiments.neff.bath.NeffMixing"
    assert cfg.bath.osc_scale == cfg.model.mixing.osc_scale
    assert cfg.bath.psd_cap == cfg.model.mixing.psd_cap
    assert cfg.bath.kernel_offdiag == cfg.model.mixing.kernel_offdiag is True
    # the flavour source stays OUT of the Patankar rate by default: the only setting for which the
    # committed exchange is zero-sum, hence the only leak-free one (v8.1 (C))
    assert cfg.bath.osc_implicit == cfg.model.mixing.osc_implicit == 0.0
    assert cfg.evolution.integrator == neff.evolution.integrator
    for gone in ("eps_floor", "dict_rate_scales", "dict_conc_shifts", "dict_dedup_rtol"):
        assert gone not in cfg.model.mixing
