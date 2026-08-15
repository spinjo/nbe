from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import ConfigCompositionException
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
    """condition_dim/force_mlp exist in the composed detbal particle config (not just code defaults)
    and default to the direct-parameter, non-MLP wiring."""
    cfg = _compose("detbal")
    assert "condition_dim" in cfg.particle0 and cfg.particle0.condition_dim == 0
    assert "force_mlp" in cfg.particle0 and cfg.particle0.force_mlp is False


def test_detbal_default_is_direct_parameter():
    """Wired condition_dim=0 (force_mlp=False) -> _DirectParams wrapper (the detbal natgrad-efficient head)."""
    from beans.particle import _DirectParams

    cfg = _compose("detbal")
    particle = instantiate(cfg.particle0)
    assert particle.condition_dim == 0
    assert isinstance(particle.net, _DirectParams)


def test_condition_dim_override_builds_mlp():
    """condition_dim>0 is config-reachable: an override selects the MLP-head branch."""
    cfg = _compose("detbal", overrides=["particle0.condition_dim=2"])
    particle = instantiate(cfg.particle0)
    assert particle.condition_dim == 2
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


def test_inner_mc_allocation_is_one_bool():
    """The per-process inner-MC split is a single bool: the old `collision.allocation` section
    (mode/floor/halflife) is gone, so a stale override of it fails to compose instead of silently
    doing nothing."""
    for name in ("best_2to3", "neff_runC", "phi4_1"):
        cfg = _compose(name)
        assert "allocation" not in cfg.collision
        assert cfg.collision.allocate_dynamic is True

    with pytest.raises(ConfigCompositionException):
        _compose("best_2to3", ["collision.allocation.mode=uniform"])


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
    # TOTAL budgets, and ROUND ones: the npz name carries this number and best_collision.txt quotes
    # it as N/point, so it has to mean the same thing as the 2->2 budget. The 2->3 bath carries two
    # processes, so 1e6 total is 500k each.
    assert list(collision3.evaluation.nsamples_collision) == [1000, 10000, 1000000]


def test_march_npz_dir_off_by_default_in_every_neff_config():
    """The march export is opt-in (a scan of 40 arms must not overwrite one paper npz 40 times);
    the stem is shared, so the caller separates arms by directory or by overriding the name."""
    for name in (
        "neff",
        "neff_runB",
        "neff_runC",
        "neff_runC_fd",
        "neff_emonly",
        "neff_mixing",
        "neff_iia",
        "neff_iia_emonly",
        "neff_iia_rho",
        "neff_iia_rho_emonly",
        "neff_iia_rho2d",
    ):
        cfg = _compose(name)
        assert cfg.evaluation.march_npz_dir is None, name
        assert cfg.evaluation.march_npz_name == "neff_evolution", name


def test_neutrino_fd_is_declared_in_every_neff_config():
    """The FD cross-check has to be reachable as a plain CLI override from any neff-family config --
    hydra's struct mode rejects an override of a key that only neff_runC_fd.yaml introduces, so the
    key is declared (false) in the base and the arm dies at config parse without it."""
    for name in ("neff", "neff_runC", "neff_emonly", "neff_iia", "neff_iia_emonly"):
        cfg = _compose(name)
        assert cfg.model.neutrino_fd is False, name
        # the richer (T, mu) ansatz is the default arm; false is the one-parameter T-only form
        assert cfg.model.neutrino_fd_mu is True, name
    assert _compose("neff_runC_fd").model.neutrino_fd is True


def test_neff_iia_config_wires_the_bsm_species_to_the_em_node():
    """model.bsm is the whole config surface of scenario iia: the experiment turns it into the two
    equilibrium species on the EM node. The masses are physical (MeV), the A' mass is derived, and
    `enabled: false` must leave a plain SM Run C behind."""
    cfg = _compose("neff_iia")
    b = cfg.model.bsm
    assert bool(b.enabled) and float(b.m_phi) > 0
    assert 2.0 <= float(b.r) <= 2.7  # 2 m_phi < m_A' <= 2.7 m_phi (their eq. 5)
    assert (int(b.phi_dofs), int(b.ap_dofs)) == (2, 3)  # complex scalar, massive vector
    # the paper's SM reference is the QED-inclusive 3.044, so the scan carries the QED EoS
    assert cfg.model.background.qed_order == 3
    assert not cfg.em_closure.enabled  # its rho_EM0 baseline does not know about the BSM species
    # the first march step is committed with NO error estimate, and with BSM species x0 can already be
    # inside the phi/A' annihilation: 0.2 costs -3.4e-3 in N_eff at m_phi=30, 0.02 costs +4e-5
    assert cfg.evolution.dlogx <= 0.02 < _compose("neff_runC").evolution.dlogx
    # the neutrino sector is untouched: same species, same processes as Run C
    runc = _compose("neff_runC")
    assert cfg.model.processes == runc.model.processes
    assert len(cfg.particles.modules) == len(runc.particles.modules)
    # Run A variant marches the EM sector alone on a dense fixed grid
    emonly = _compose("neff_iia_emonly")
    assert emonly.model.background.em_only and not emonly.model.background.coupling
    assert emonly.model.bsm.m_phi == b.m_phi and emonly.evolution.step_control == "fixed"
    # the per-point config must stay unconditional: one control point, no condition channel anywhere
    assert b.log_mass_width == 0.0
    assert cfg.evaluation.num_masses == 1
    assert all(mod.condition_dim == 0 for mod in cfg.particles.modules)


def test_neff_iia_rho_config_carries_the_conditional_companions():
    """log_mass_width is the on/off knob for the amortized march; the settings that make a
    condition-conditional fit work (the Ns-space solver, an odd control grid that doubles as the discrete
    condition support -- which is also what splits the pin rows per control point) have to come with it or
    the run is silently prior-averaged."""
    cfg = _compose("neff_iia_rho")
    assert cfg.model.bsm.log_mass_width > 0.0
    assert cfg.evaluation.num_masses > 1 and cfg.evaluation.num_masses % 2 == 1
    # the discrete mass support is what resolves the pin rows per control point; a continuous prior
    # would pin the prior AVERAGE (and warns at startup)
    assert cfg.model.bsm.mass_support == cfg.evaluation.num_masses
    assert cfg.training.natgrad.solver.name == "gram"  # MLP heads: Np >> Ns
    # the mass prior spans [1, 30] MeV around its geometric centre
    m, w = float(cfg.model.bsm.m_phi), float(cfg.model.bsm.log_mass_width)
    assert m * 10.0**-w == pytest.approx(1.0, rel=1e-3)
    assert m * 10.0**w == pytest.approx(30.0, rel=1e-3)
    # the blind first step stays small: under conditioning it must suit the HEAVIEST mass in the prior
    assert cfg.evolution.dlogx <= 0.02
    emonly = _compose("neff_iia_rho_emonly")
    assert emonly.model.background.em_only and emonly.model.bsm.log_mass_width == w
    # the r axis is opt-in: 1-D configs must stay fixed-r (comparable to every existing arm)
    assert cfg.model.bsm.r_bounds is None and cfg.evaluation.num_r == 1


def test_neff_iia_rho2d_config_carries_the_r_axis_companions():
    """r_bounds is the on/off knob for the joint (m_phi, r) march. The MASS axis is stratified, the r
    axis is not: the flux keys on the axes the batch can afford and prior-averages the rest, so a
    continuous r keeps the mass strata at full width -- and the plane is evaluated at r values no
    3-point support could have trained (scan31: +-0.09 in N_eff invented between them)."""
    cfg = _compose("neff_iia_rho2d")
    b = cfg.model.bsm
    assert b.r_bounds is not None and b.log_mass_width > 0.0
    lo, hi = (float(v) for v in b.r_bounds)
    assert 2.0 <= lo < hi <= 2.7  # the paper's viable band (their eq. 5)
    assert cfg.evaluation.num_r >= 3  # both anchors plus the centre are eval points
    assert b.r_support is None
    assert b.mass_support == cfg.evaluation.num_masses  # reported points must be sampled points
    # everything else rides on neff_iia_rho unchanged
    rho1d = _compose("neff_iia_rho")
    assert cfg.evaluation.num_masses == rho1d.evaluation.num_masses
    assert cfg.training.natgrad.solver.name == "gram"


def test_the_flux_supports_default_to_a_continuous_draw():
    """null on either axis is a continuous prior -- allowed, but it collapses the flux strata, so the
    shipped conditional configs must set both explicitly rather than inherit the default."""
    base = _compose("neff_iia")
    assert base.model.bsm.mass_support is None and base.model.bsm.r_support is None
    assert _compose("neff_iia_rho").model.bsm.mass_support == 9


def test_coupling_prior_off_by_default_and_wired_in_the_rho_configs():
    """log_coupling_width is the single on/off knob: 0 in the shipped BEST configs (so the direct
    params head and the unconditional march are unchanged), 1 in the _rho variants, which must also
    carry the companion settings the conditional head needs."""
    base = _compose("best_2to2", overrides=["exp_type=best_2to2"])
    assert base.model.log_coupling_width == 0.0
    assert base.evaluation.num_couplings == 1
    assert base.model.coupling_support == 0  # continuous == the unconditional single-point pin

    condition = _compose("best_2to2_rho", overrides=["exp_type=best_2to2"])
    assert condition.model.log_coupling_width > 0.0
    assert condition.evaluation.num_couplings > 1
    assert (
        condition.evaluation.num_couplings % 2 == 1
    )  # odd -> both grids contain the reference condition=0
    # discrete support == the eval grid: the pin rows split per control point instead of pinning
    # the prior average, and every reported coupling is a sampled one
    assert condition.model.coupling_support == condition.evaluation.num_couplings
    # the pretrain basin gate must stay ARMED on a multi-hour conditional run
    assert condition.pretrain.gate_val_tol is not None
    # Np >> Ns on an MLP head: the default `naive` solver would form an (Np, Np) matrix
    assert condition.training.natgrad.solver.name == "gram"
    # both keep the paper's window; only the LOW end moves, so the fastest coupling -- whose whole
    # transient is over by t_max/10^w -- is still resolved instead of crossed in one step
    assert condition.evolution.t_max == base.evolution.t_max
    assert condition.evolution.dlogx_min < base.evolution.dlogx_min
    assert condition.evolution.dlogx < base.evolution.dlogx


def test_condition_prior_selects_the_head():
    """The knob reaches the model through ConditionPrior.dim (set onto particle0 by the experiment's
    init_physics_pre), so width>0 must give exactly one condition channel."""
    from beans.conditioning import ConditionPrior, LogAxis

    assert (
        ConditionPrior(coupling=None).dim == 0
    )  # width 0 -> no axis, exactly as the experiment does
    assert ConditionPrior(coupling=LogAxis(1.0)).dim == 1
    cfg = _compose("best_2to2_rho", overrides=["exp_type=best_2to2"])
    width = float(cfg.model.log_coupling_width)
    cfg.particle0.condition_dim = ConditionPrior(
        coupling=LogAxis(width) if width > 0.0 else None
    ).dim
    particle = instantiate(cfg.particle0)
    assert particle.condition_dim == 1
    assert isinstance(particle.net, MLP) and particle.net._in_channels == 1


def test_force_mlp_override_builds_net_at_zero_condition_dim():
    """force_mlp=true is config-reachable: an MLP head is built at condition_dim=0 with in_channels=0"""
    from beans.mlp import MLP

    cfg = _compose("detbal", overrides=["particle0.force_mlp=true"])
    particle = instantiate(cfg.particle0)
    assert particle.condition_dim == 0 and particle.force_mlp is True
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
