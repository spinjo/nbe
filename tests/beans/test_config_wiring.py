from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import ConfigCompositionException
from hydra.utils import instantiate
from omegaconf import OmegaConf, open_dict

from beans.mlp import MLP

CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "config")


def _compose(name, overrides=None):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name=name, overrides=overrides or [])


def test_detbal_default_is_the_direct_parameter_head():
    """condition_dim exists in the composed config, not just as a code default, and selects the
    direct-params head."""
    cfg = _compose("detbal")
    assert "condition_dim" in cfg.particle0 and cfg.particle0.condition_dim == 0


def test_inner_mc_allocation_has_no_config_surface():
    """The per-process inner-MC split is always dynamic, and a stale override of a retired
    allocation key must fail to compose rather than silently do nothing."""
    for name in ("best_2to3", "neff_nomix", "phi4_1"):
        cfg = _compose(name)
        assert "allocation" not in cfg.collision and "allocate_dynamic" not in cfg.collision

    for stale in ("collision.allocation.mode=uniform", "collision.allocate_dynamic=false"):
        with pytest.raises(ConfigCompositionException):
            _compose("best_2to3", [stale])


def test_collision_npz_dir_off_by_default_on_for_the_paper_config():
    """Only the *_collision configs export the paper npz files; a plain march must not write into
    paper/. The two processes share that directory, so their stems must differ."""
    assert _compose("best_2to2").evaluation.collision_npz_dir is None
    assert _compose("best_2to3").evaluation.collision_npz_dir is None
    collision = _compose("best_2to2_collision")
    assert collision.evaluation.collision_npz_dir == "paper/best_collision"
    assert collision.evaluation.collision_npz_prefix == "beans_collision"
    assert collision.evaluation.nsamples_collision

    collision3 = _compose("best_2to3_collision")
    assert collision3.exp_type == "best_2to3"  # what makes _eval_collision skip the 2->2 analytic
    assert collision3.evaluation.collision_npz_dir == "paper/best_collision"
    assert collision3.evaluation.collision_npz_prefix == "beans_collision_2to3"
    # total budgets, and round ones: the npz name carries this number and best_collision.txt
    # quotes it as N/point, so it has to mean the same thing as the 2->2 budget. The 2->3 bath
    # carries two processes, so the total is split across them.
    assert list(collision3.evaluation.nsamples_collision) == [1000, 10000, 1000000]


def test_march_npz_dir_off_by_default_in_every_neff_config():
    """The march export is opt-in (a scan of 40 arms must not overwrite one paper npz 40 times);
    the stem is shared, so the caller separates arms by directory or by overriding the name."""
    for name in (
        "neff",
        "neff_uncoupled",
        "neff_nomix",
        "neff_nomix_fd",
        "neff_emonly",
        "neff_atao",
        "neff_atao_fd",
        "neff_fast",
        "neff_fast_nomix",
        "neff_precision",
        "neff_precision_nomix",
        "neff_bennett2020",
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
    """The FD keys are declared in every neff base config, so a plain CLI override reaches them
    instead of dying in hydra's struct mode."""
    for name in ("neff", "neff_nomix", "neff_emonly", "neff_iia", "neff_iia_emonly"):
        cfg = _compose(name)
        assert cfg.model.neutrino_fd is False, name
        # the richer (T, mu) ansatz is the default arm; false is the one-parameter T-only form
        assert cfg.model.neutrino_fd_mu is True, name
    assert _compose("neff_nomix_fd").model.neutrino_fd is True
    # the ATAO twin: same ansatz, one per eigenstate, and it must keep the mixing bath
    atao_fd = _compose("neff_atao_fd", overrides=["exp_type=neff_atao"])
    assert atao_fd.model.neutrino_fd is True
    assert atao_fd.bath._target_ == "experiments.neff.bath.NeffATAO"
    assert len(atao_fd.particles.modules) == 3


def test_neff_iia_config_wires_the_bsm_species_to_the_em_node():
    """model.bsm is the whole config surface of scenario iia, and disabling it leaves a plain SM
    coupled run behind."""
    cfg = _compose("neff_iia")
    b = cfg.model.bsm
    assert bool(b.enabled) and float(b.m_phi) > 0
    assert 2.0 <= float(b.r) <= 2.7
    assert (int(b.phi_dofs), int(b.ap_dofs)) == (2, 3)
    # the paper's SM reference is the QED-inclusive 3.044, so the scan carries the QED EoS
    assert cfg.model.background.qed_order == 3
    assert not cfg.em_closure.enabled  # its rho_EM0 baseline does not know about the BSM species
    # the first march step is committed with no error estimate, and with BSM species x0 can
    # already be inside the phi/A' annihilation, so it has to stay small
    assert cfg.evolution.dlogx <= 0.02 < _compose("neff_nomix").evolution.dlogx
    # the neutrino sector is untouched: same species, same processes as Run C
    runc = _compose("neff_nomix")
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
    """log_mass_width switches on the amortized march, and the settings a conditional fit needs have
    to come with it."""
    cfg = _compose("neff_iia_rho")
    assert cfg.model.bsm.log_mass_width > 0.0
    assert cfg.evaluation.num_masses > 1 and cfg.evaluation.num_masses % 2 == 1
    assert cfg.training.natgrad.solver.name == "gram"  # MLP heads: Np >> Ns
    # the mass prior spans [1, 30] MeV around its geometric centre
    m, w = float(cfg.model.bsm.m_phi), float(cfg.model.bsm.log_mass_width)
    assert m * 10.0**-w == pytest.approx(1.0, rel=1e-3)
    assert m * 10.0**w == pytest.approx(30.0, rel=1e-3)
    # the blind first step stays small: under conditioning it must suit the heaviest mass in the
    # prior
    assert cfg.evolution.dlogx <= 0.02
    emonly = _compose("neff_iia_rho_emonly")
    assert emonly.model.background.em_only and emonly.model.bsm.log_mass_width == w
    # the r axis is opt-in: 1-D configs must stay fixed-r (comparable to every existing arm)
    assert cfg.model.bsm.r_bounds is None and cfg.evaluation.num_r == 1


def test_neff_iia_rho2d_config_carries_the_r_axis_companions():
    """r_bounds switches on the joint (m_phi, r) march, with both axes continuous so the plane is
    trained everywhere it is evaluated."""
    cfg = _compose("neff_iia_rho2d")
    b = cfg.model.bsm
    assert b.r_bounds is not None and b.log_mass_width > 0.0
    lo, hi = (float(v) for v in b.r_bounds)
    assert 2.0 <= lo < hi <= 2.7  # the paper's viable band (their eq. 5)
    assert cfg.evaluation.num_r >= 3  # both anchors plus the centre are eval points
    # everything else rides on neff_iia_rho unchanged
    rho1d = _compose("neff_iia_rho")
    assert cfg.evaluation.num_masses == rho1d.evaluation.num_masses
    assert cfg.training.natgrad.solver.name == "gram"


def test_coupling_prior_off_by_default_and_wired_in_the_rho_configs():
    """log_coupling_width is the single on/off knob, zero in the shipped BEST configs and armed with
    its companion settings in the _rho variants."""
    base = _compose("best_2to2", overrides=["exp_type=best_2to2"])
    assert base.model.log_coupling_width == 0.0
    assert base.evaluation.num_couplings == 1

    condition = _compose("best_2to2_rho", overrides=["exp_type=best_2to2"])
    assert condition.model.log_coupling_width > 0.0
    assert condition.evaluation.num_couplings > 1
    # odd -> both grids contain the reference condition=0
    assert condition.evaluation.num_couplings % 2 == 1
    # the pretrain basin gate must stay armed on a multi-hour conditional run
    assert condition.pretrain.gate_val_tol is not None
    # Np >> Ns on an MLP head: the default `naive` solver would form an (Np, Np) matrix
    assert condition.training.natgrad.solver.name == "gram"
    # both keep the paper's window; only the low end moves, so the fastest coupling -- whose whole
    # transient is over by t_max/10^w -- is still resolved instead of crossed in one step
    assert condition.evolution.t_max == base.evolution.t_max
    assert condition.evolution.dlogx_min < base.evolution.dlogx_min
    assert condition.evolution.dlogx < base.evolution.dlogx


def test_condition_prior_selects_the_head():
    """The knob reaches the model through ConditionPrior.dim (set onto particle0 by the experiment's
    init_physics_pre), so width>0 must give exactly one condition channel."""
    from beans.conditioning import ConditionPrior, LogAxis

    cfg = _compose("best_2to2_rho", overrides=["exp_type=best_2to2"])
    width = float(cfg.model.log_coupling_width)
    cfg.particle0.condition_dim = ConditionPrior(
        coupling=LogAxis(width) if width > 0.0 else None
    ).dim
    particle = instantiate(cfg.particle0)
    assert particle.condition_dim == 1
    assert isinstance(particle.net, MLP) and particle.net._in_channels == 1


def test_neff_atao_config_marches_three_eigenstates_on_the_default_scheme():
    """Three species at dofs=2 with every mixing knob wired to the bath, on the coupled run's own
    physics, so the difference against neff_nomix is the mixing imprint alone."""
    cfg = _compose("neff_atao", overrides=["exp_type=neff_atao"])
    runC = _compose("neff_nomix")
    assert len(cfg.particles.modules) == 3
    assert cfg.model.neutrino.dofs == 2  # applied to all three modules by init_physics_pre
    assert cfg.bath._target_ == "experiments.neff.bath.NeffATAO"
    wired = (
        "sin2_th12",
        "sin2_th13",
        "sin2_th23",
        "inverted_ordering",
        "dm2_21",
        "dm2_3l_no",
        "dm2_3l_io",
        "coupling_scheme",
        "sin2w_shift",
        "self_potential",
        "self_potential_num_quad",
        "self_potential_floor",
    )
    for key in wired:
        assert cfg.bath[key] == cfg.model.mixing[key], key
    # every mixing key reaches the bath: an undeclared one is a silent hole, not an override
    assert set(cfg.model.mixing) == set(wired)
    assert cfg.model.mixing.inverted_ordering is False
    assert cfg.model.mixing.self_potential is True
    assert cfg.model.mixing.coupling_scheme == "ht_me"
    assert cfg.model.processes == runC.model.processes == "all"
    assert cfg.model.background.coupling is runC.model.background.coupling is True
    assert cfg.evolution.logx_min == runC.evolution.logx_min
    assert cfg.evolution.logx_max == runC.evolution.logx_max
    assert cfg.evolution.integrator == runC.evolution.integrator
    for gone in ("osc_scale", "osc_implicit", "psd_cap", "kernel_offdiag"):
        assert gone not in cfg.model.mixing and gone not in cfg.bath, gone


@pytest.mark.parametrize("shift", [None, 1e-9])
def test_electron_particle_solver_diag_shift_reaches_the_em_particle(shift):
    """electron_particle.solver_diag_shift constructs under EMParticle, the class
    experiments/neff/experiment.py retargets the node to at runtime."""
    over = [] if shift is None else [f"electron_particle.solver_diag_shift={shift}"]
    cfg = _compose("neff_nomix", ["model.background.qed_order=3", *over])
    m = cfg.model
    want = 1e-12 if shift is None else shift

    e = cfg.electron_particle.copy()
    with open_dict(e):  # what init_physics does to the node before instantiate
        e._target_ = "experiments.neff.particle.EMParticle"
        e.is_boson, e.mass, e.mass0, e.dofs = (
            False,
            m.electron.mass,
            m.electron.mass0,
            m.electron.dofs,
        )
        e.photon_dofs = m.photon.dofs
        e.qed_order = m.background.qed_order
        e.qed_num_quad_2d = m.background.qed_num_quad_2d
        e.thermal_mass = m.background.thermal_mass
    em = instantiate(e, _convert_="all")
    assert em.solver_diag_shift == want
    # one parameter, so this knob can only rescale the step by 1/(1+ds)
    assert sum(p.numel() for p in em.parameters()) == 1


def test_qed_order_is_pinned_where_the_budget_says():
    """O(e^5) is the family default, so no leg may run different EM physics from the quoted
    number; neff_uncoupled, neff_iia and neff_bennett2020 pin their own order."""
    for name, order in (
        ("neff", 5),
        ("neff_nomix", 5),
        ("neff_atao", 5),
        ("neff_fast", 5),
        ("neff_fast_nomix", 5),
        ("neff_precision", 5),
        ("neff_precision_nomix", 5),
        ("neff_bennett2020", 3),
        ("neff_iia", 3),
        ("neff_uncoupled", 0),
    ):
        assert _compose(name).model.background.qed_order == order, name
        # B21 type (a) in every leg, the pinned-order ones included (NEFF_THERMAL_MASS.md)
        assert _compose(name).model.background.thermal_mass is True, name
    assert _compose("neff_precision").model.background.qed_damp_constants is True


def test_the_neff_family_is_a_leg_times_a_stepping_rung():
    """Each runnable neff config is exactly a physics leg plus a stepping rung and nothing of its
    own, so composing the two by hand reproduces it key for key."""
    for name, leg, rung in (
        ("neff_precision", "neff_atao", "neff_converged"),
        ("neff_precision_nomix", "neff_nomix", "neff_converged"),
        ("neff_fast", "neff_atao", "neff_screening"),
        ("neff_fast_nomix", "neff_nomix", "neff_screening"),
    ):
        built = OmegaConf.merge(_compose(leg), OmegaConf.load(f"config/{rung}.yaml"))
        built.exp_name = name
        assert OmegaConf.to_container(built, resolve=True) == OmegaConf.to_container(
            _compose(name), resolve=True
        ), name

    # the two rungs differ in the accuracy dials alone -- same physics, solved harder
    fast, prec = _compose("neff_fast"), _compose("neff_precision")
    differing = {
        k
        for k in ("evolution", "training", "collision", "model", "picard", "particle0")
        if OmegaConf.to_container(fast[k], resolve=True)
        != OmegaConf.to_container(prec[k], resolve=True)
    }
    assert differing == {"evolution", "training"}, differing
    assert fast.model.background.qed_order == prec.model.background.qed_order
    assert fast.particle0.generator_kwargs.num_quad == prec.particle0.generator_kwargs.num_quad
    assert fast.collision.nsamples == prec.collision.nsamples  # the per-carrier budget is matched
    # the head cap is the largest single effect measured; the cheap rung must not loosen it
    assert fast.evolution.dlogx_max == prec.evolution.dlogx_max == 0.025
    assert fast.evolution.error_norm.rtol > prec.evolution.error_norm.rtol
    assert fast.training.batchsize < prec.training.batchsize
