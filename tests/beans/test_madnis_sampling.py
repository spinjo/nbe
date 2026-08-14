"""MadNIS importance-sampling flow: unit-cube transforms, unbiasedness, and the score identity.

Kept light (no march / no heavy e2e): tiny flows, small batches. The plain-path byte-identity is
covered by the existing test_collision_step_term.py exact-equality tests (they run the madnis=None
branch), so here we only assert the off-path builds no flow.
"""

import pytest
import torch
from omegaconf import OmegaConf

import beans.bath as bath_mod
from beans.bath import Bath, CollisionTerm
from beans.natgrad.flow_condition import FlowCondition, automatic_names, forced_conditions
from beans.particle import EquilibriumParticle, LearnedParticle

UNIT_MAPS = ["exp", "scaled_exp", "weibull"]

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)
# full config (as the bath receives from cfg.collision.madnis); training.mode=None -> no FlowTrainer
MADNIS_CFG = OmegaConf.create(
    dict(
        enabled=True,
        bin_count=10,
        subnet_hidden_dim=16,
        subnet_layers=2,
        loss="variance",
        training=dict(
            mode=None,
            lr=1e-3,
            train_samples=512,
            init_seed=None,
            march_updates=True,
            line_search=True,
            max_backtracks=5,
            holdout_frac=0.25,
            accept_margin_sem=1.0,
            trust_region_c=1e-2,
            lm=dict(
                enabled=True,
                raise_factor=10.0,
                decay_factor=2.0,
                diag_shift_min=1e-8,
                diag_shift_max=1e-1,
                max_retries=2,
            ),
            solver=dict(name="gram", diag_shift=1e-5, rcond=None, k=None, power_iterations=2),
        ),
    )
)


class _PosLambdaCollision(CollisionTerm):
    """amp=1, Lambda=+1 => integrand == det (a pure phase-space-volume estimator, proposal-independent
    in expectation -- the basis of the unbiasedness test)."""

    def get_amplitude(self, p):
        s = p[..., 0, 0]
        return torch.ones_like(s), torch.zeros_like(s)

    def get_Lambda(self, p, with_kappa=False):
        o = torch.ones(p.shape[:-2], dtype=p.dtype, device=p.device)
        kappa = torch.zeros_like(o) if with_kappa else None
        return o, o, torch.zeros_like(o), kappa


class _ConstAmpCollision(CollisionTerm):
    """Constant amplitude, real get_Lambda (so exact equilibrium -> 0)."""

    def get_amplitude(self, p):
        s = p[..., 0, 0]
        return torch.ones_like(s), torch.zeros_like(s)


class _MadnisMockBath(Bath):
    def __init__(
        self, particles, idxs_in=(0, 0), idxs_out=(0, 0), madnis=None, cls=_PosLambdaCollision
    ):
        super().__init__(particles, mP=1e10, mass0=1.0, madnis=madnis)
        procs = [cls(idxs_in=idxs_in, idxs_out=idxs_out, particles=particles)]
        self.process_list = procs
        self.process_list_by_particle = {0: procs}


def _learned_particle(mass=0.0, is_boson=True, n_dist=8, unit_map="exp"):
    return LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        unit_map=unit_map,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )


# --------------------------------------------------------------------------- transforms


def _check_transform(particle, ns=6):
    particle.prepare(torch.zeros(ns, getattr(particle, "num_rho", 0) or 0))
    y = torch.linspace(0.05, 8.0, 40).unsqueeze(0).expand(ns, -1).clone()

    u, ld_to = particle.map_to_unit(y)
    assert (u > 0).all() and (u < 1).all()

    # round trip y -> u -> y
    y_back, ld_from = particle.map_from_unit(u)
    torch.testing.assert_close(y_back, y, rtol=1e-8, atol=1e-8)
    # inverse log-det is the exact negative at the same point
    torch.testing.assert_close(ld_from, -ld_to, rtol=1e-8, atol=1e-8)

    # forward log-det vs central finite difference of u(y)
    h = 1e-6
    du = (particle.map_to_unit(y + h)[0] - particle.map_to_unit(y - h)[0]) / (2 * h)
    torch.testing.assert_close(ld_to, du.abs().log(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("unit_map", UNIT_MAPS)
def test_transform_learned_massless_boson(unit_map):
    torch.set_default_dtype(torch.float64)
    _check_transform(_learned_particle(mass=0.0, is_boson=True, unit_map=unit_map))


@pytest.mark.parametrize("unit_map", UNIT_MAPS)
def test_transform_learned_massive_fermion(unit_map):
    torch.set_default_dtype(torch.float64)
    _check_transform(_learned_particle(mass=1.3, is_boson=False, unit_map=unit_map))


def test_transform_equilibrium_massive():
    # EquilibriumParticle stays pinned to "exp" in v1
    torch.set_default_dtype(torch.float64)
    _check_transform(EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1))


@pytest.mark.parametrize("unit_map", UNIT_MAPS)
def test_transform_clamps_extremes(unit_map):
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=0.0, unit_map=unit_map)
    p.prepare(torch.zeros(1, 0))
    y = torch.tensor([[1e-12, 1e3]])
    u, ld_to = p.map_to_unit(y)
    assert torch.isfinite(u).all() and torch.isfinite(ld_to).all()
    assert (u > 0).all() and (u < 1).all()
    y_back, ld_from = p.map_from_unit(u.clamp(1e-12, 1 - 1e-12))
    assert torch.isfinite(y_back).all() and torch.isfinite(ld_from).all()


def test_dynamic_map_params_track_a_mixture_tilt():
    # a rate-channel tilt changes E[z] -> scaled_exp's b = 1/E[z] must track it
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=0.0, is_boson=True, unit_map="scaled_exp")
    p.prepare(torch.zeros(4, 0))
    (b_before,) = p._unit_map_params
    gen = p.generator.generator
    with torch.no_grad():  # raise every rate -> shrinks E[z] -> raises b=1/E[z]
        gp = p.net.generator_params
        raw = gp.reshape(*gp.shape[:-1], gen.n_dist, gen.CHANNELS).clone()
        raw[..., 1] += 0.5
        gp.copy_(raw.reshape(gp.shape))
    p.prepare(torch.zeros(4, 0))
    (b_after,) = p._unit_map_params
    assert (b_after > b_before).all()


def test_unit_map_rejects_unknown_kind():
    with pytest.raises(AssertionError):
        _learned_particle(unit_map="not_a_map")


def test_equilibrium_particle_rejects_dynamic_map():
    # EquilibriumParticle.prepare() never populates _unit_map_params (v1 pin to "exp") -> a dynamic
    # kind must fail loudly at map time, not silently fall back
    torch.set_default_dtype(torch.float64)
    p = EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1, unit_map="weibull")
    p.prepare(torch.zeros(4, 0))
    y = torch.tensor([[1.0, 2.0]])
    with pytest.raises(RuntimeError):
        p.map_to_unit(y)


# --------------------------------------------------------------------------- wiring / off-path


def test_off_path_builds_no_flow():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p = _learned_particle()
    bath = _MadnisMockBath([p], madnis=None)
    p.prepare(torch.zeros(6, 0))
    y1, _ = p.sample(1)

    torch.manual_seed(3)
    a = bath.get_collision_step_term(y1, 64)
    assert bath.process_list[0]._flow_fwd is None  # nothing constructed when disabled
    torch.manual_seed(3)
    b = bath.get_collision_step_term(y1, 64)
    torch.testing.assert_close(a.step_term, b.step_term, rtol=0, atol=0)  # deterministic


def test_disabled_flag_is_off():
    torch.set_default_dtype(torch.float64)
    p = _learned_particle()
    bath = _MadnisMockBath([p], madnis=OmegaConf.merge(MADNIS_CFG, {"enabled": False}))
    assert bath.madnis_cfg is None


# --------------------------------------------------------------------------- unbiasedness


def _unbiased(idxs_in, idxs_out, unit_map="exp"):
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=1.0, is_boson=True, unit_map=unit_map)
    p.prepare(torch.zeros(6, 0))
    torch.manual_seed(0)
    y1, _ = p.sample(1)

    torch.manual_seed(1)
    off = _MadnisMockBath([p], idxs_in, idxs_out, madnis=None).get_collision_step_term(
        y1, 800, accumulate=1
    )
    torch.manual_seed(1)
    on = _MadnisMockBath([p], idxs_in, idxs_out, madnis=MADNIS_CFG).get_collision_step_term(
        y1, 800, accumulate=1
    )
    combined = (off.std**2 + on.std**2).sqrt()
    assert ((on.step_term - off.step_term).abs() < 6 * combined).all()
    assert torch.isfinite(on.step_term).all()


def test_unbiased_2to2():
    _unbiased((0, 0), (0, 0))


def test_unbiased_2to3():
    _unbiased((0, 0), (0, 0, 0))  # number-changing channel


def test_unbiased_unconditional_flow():
    """The estimator invariant does not depend on the condition set: same check with the flow forced
    unconditional (the pre-conditioning proposal family)."""
    with forced_conditions([]):
        _unbiased((0, 0), (0, 0))


# --------------------------------------------------------------------------- gauge fixing


def test_get_Lambda_is_rotation_invariant():
    """The premise the gauge-fixed parametrization rests on (bath._FlowLayout): the integrand is a
    function of |p| and invariants only, so rotating the WHOLE configuration changes nothing -- which
    is what makes pinning the observed leg to +z a free choice. If a species ever reads momentum
    COMPONENTS, this is the test that catches it."""
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=1.0)
    p.prepare(torch.zeros(4, 0))
    torch.manual_seed(0)
    y1, _ = p.sample(1)
    proc = _MadnisMockBath([p], (0, 0), (0, 0), cls=_ConstAmpCollision).process_list[0]
    torch.manual_seed(3)
    p_lab, _ = proc.sample_phase_space(16, y1=y1, for_training=False)

    g = torch.Generator().manual_seed(7)
    rot, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=p_lab.dtype))
    rot = rot * torch.linalg.det(rot).sign()  # proper rotation, no parity flip
    turned = p_lab.clone()
    turned[..., 1:] = p_lab[..., 1:] @ rot.T

    for before, after in zip(proc.get_Lambda(p_lab), proc.get_Lambda(turned), strict=True):
        if before is not None:
            torch.testing.assert_close(before, after, rtol=1e-11, atol=1e-11)


def test_flow_layout_drops_exactly_one_gauge_azimuth():
    """The first free leg's azimuth is the residual rotation about the observed leg and carries no
    integrand dependence, so it is drawn but never flowed; every other integration variable is."""
    for idxs_in, idxs_out, dim in (
        ((0, 0), (0, 0), 4),  # 2->2: was 5
        ((0, 0), (0, 0, 0), 7),  # 2->3: was 8
        ((0, 0, 0), (0, 0, 0), 10),  # 3->3: was 11
    ):
        proc = CollisionTerm(idxs_in=idxs_in, idxs_out=idxs_out, particles=[_learned_particle()])
        lay = proc._flow_layout
        assert proc._madnis_D == dim == lay.dim
        assert lay.dphi[0] is None and all(c is not None for c in lay.dphi[1:])
        used = [*lay.y, *lay.costheta, *(c for c in lay.dphi if c is not None)]
        used += list(range(lay.randoms.start, lay.randoms.stop))
        assert sorted(used) == list(range(dim))  # a partition: no column reused or skipped


def test_the_gauge_azimuth_cannot_reach_the_integrand():
    """Freezing the gauge azimuth at two different values, everything else identical, must leave the
    estimator bit-identical -- with a NON-identity flow, so this also proves the column really is
    excluded from the flow's input (an identity flow would pass either way)."""
    torch.set_default_dtype(torch.float64)
    real_angles = bath_mod.sample_spherical_angles
    p = _learned_particle(mass=1.0)
    p.prepare(torch.zeros(6, 0))
    torch.manual_seed(0)
    y1, _ = p.sample(1)
    # ONE bath: madspace's own parameter init is unseeded, so two flows are never comparable
    bath = _MadnisMockBath([p], (0, 0), (0, 0), madnis=MADNIS_CFG)
    bath._ensure_madnis(y1.device)
    g = torch.Generator().manual_seed(11)  # a flow that actually moves the cube
    with torch.no_grad():
        for t in bath.process_list[0]._flow_fwd.global_params.values():
            t.add_(0.05 * torch.randn(t.shape, generator=g, dtype=t.dtype))

    def step_term_at(phi_value):
        def fixed_phi(shape, device=None, dtype=None):
            phi, theta, prob = real_angles(shape, device, dtype)
            return torch.full_like(phi, phi_value), theta, prob

        bath_mod.sample_spherical_angles = fixed_phi
        try:
            torch.manual_seed(5)
            return bath.get_collision_step_term(y1, 128).step_term
        finally:
            bath_mod.sample_spherical_angles = real_angles

    torch.testing.assert_close(step_term_at(0.3), step_term_at(2.1), rtol=1e-12, atol=0)


def test_equilibrium_stationary_with_flow():
    """Exact equilibrium => Lambda=0 for any proposal => step term ~ 0 even with the flow on."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p = EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1)
    bath = _MadnisMockBath([p], madnis=MADNIS_CFG, cls=_ConstAmpCollision)
    p.prepare(torch.zeros(8, 0))
    y1, _ = p.sample(1)
    out = bath.get_collision_step_term(y1, 256)
    g_scale = (y1.reshape(-1) ** 2 * p.get_f(y1).reshape(-1)).abs().max()
    assert out.step_term.abs().max() < 1e-6 * g_scale


# --------------------------------------------------------------------------- score


def test_score_matches_log_q_sample():
    """The stashed log_q_sub equals get_madnis_score at the stashed v_sub (the score identity)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p = _learned_particle(mass=1.0, is_boson=True)
    train = OmegaConf.merge(MADNIS_CFG.training, {"mode": "natgrad", "lr": 1.0})
    bath = _MadnisMockBath(
        [p], (0, 0), (0, 0, 0), madnis=OmegaConf.merge(MADNIS_CFG, {"training": train})
    )
    p.prepare(torch.zeros(1, 0))  # shape[0]=1 broadcasts against the flat stash rows
    y1, _ = p.sample(1)
    proc = bath.process_list[0]
    bath._ensure_madnis(y1.device)
    with torch.no_grad():
        proc.sample_phase_space(128, y1)
        stash = proc._train_stash
        score = proc.get_madnis_score(stash.v, stash.cond)
    assert stash.cond.shape == (stash.v.shape[0], 1)  # y1-conditioned by default
    torch.testing.assert_close(score, stash.log_q, rtol=1e-9, atol=1e-9)
    assert torch.isfinite(score.exp()).all() and (score.exp() > 0).all()


def test_exp_unit_map_truncates_far_tail():
    """unit_map="exp" is u = 1-exp(-z), so every z past -log(eps) ~ 36 collapses onto the same u: the
    y <-> u round trip loses the value entirely there, whatever the distribution. Any consumer that
    re-derives y from u (the MadNIS score) then disagrees with what was sampled, which is why that test
    runs on the maps that scale z by the mixture's own width. Those have ceilings too, just further out
    and distribution-dependent -- this pins the fixed one."""
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=1.0, is_boson=True, unit_map="exp")
    p.prepare(torch.zeros(1, 0))
    for z, lossy in ((10.0, False), (40.0, True)):  # z = kinetic energy / T
        y = torch.tensor([[z * (z + 2.0)]]).sqrt()
        u, _ = p.map_to_unit(y)
        y_back, _ = p.map_from_unit(u)
        rel = float(((y_back - y) / y).abs().max())
        assert (rel > 1e-3) if lossy else (rel < 1e-12), f"z={z}: rel={rel:.3e}"


# --------------------------------------------------------------------------- conditioning


def _cond_proc(rho):
    """A madnis term whose particle is prepared at `rho` (the march's control points)."""
    torch.set_default_dtype(torch.float64)
    p = _learned_particle(mass=1.0, is_boson=True)
    p.prepare(rho)
    bath = _MadnisMockBath([p], (0, 0), (0, 0), madnis=MADNIS_CFG)
    bath._ensure_madnis(torch.device("cpu"))
    return bath.process_list[0]


def test_automatic_condition_set_follows_the_march():
    """y1 always; rho only when the march carries control points -- no config knob either way."""
    proc = _cond_proc(torch.zeros(4, 0))
    assert automatic_names(proc) == ["y1"]
    assert proc._flow_cond.dim == 1 and proc._flow_fwd is not None

    rho_proc = _cond_proc(torch.zeros(4, 2))  # a 2-wide rho-conditional march
    assert automatic_names(rho_proc) == ["y1", "rho"]
    assert rho_proc._flow_cond.dim == 3


def test_forced_conditions_builds_an_unconditional_flow():
    with forced_conditions([]):
        proc = _cond_proc(torch.zeros(4, 0))
    assert proc._flow_cond.dim == 0 and proc._flow_mirror.condition_dim == 0
    assert automatic_names(proc) == ["y1"]  # the override is scoped to the block


def test_y1_condition_columns_are_bounded_and_monotone():
    """Both y1 parametrizations must be strictly increasing in y1 and live in (-1, 1) -- the flow's
    subnets see them raw."""
    proc = _cond_proc(torch.zeros(6, 0))
    y1 = torch.logspace(-2, 1.5, 6).reshape(-1, 1)
    for name in ("y1", "y1_unit"):
        cols = FlowCondition([name], proc).columns(proc, y1).reshape(-1)
        assert cols.shape == (6,) and (cols > -1).all() and (cols < 1).all()
        assert (cols.diff() > 0).all(), name


def test_condition_width_change_after_build_raises():
    """A flow built before the control points were known must fail loudly, not silently drop rho."""
    proc = _cond_proc(torch.zeros(4, 0))
    cond = FlowCondition(["rho"], proc)  # width 0 at build time
    proc.particles[0].prepare(torch.zeros(4, 2))  # ... the march turns out to be rho-conditional
    with pytest.raises(RuntimeError, match="condition width changed"):
        cond.columns(proc, torch.rand(4, 1))


def test_flow_build_before_prepare_raises():
    """The condition set is frozen at build time, so an unprepared particle (unknown control-point
    width) must fail loudly instead of silently shipping a y1-only flow into a rho march."""
    torch.set_default_dtype(torch.float64)
    bath = _MadnisMockBath([_learned_particle()], (0, 0), (0, 0), madnis=MADNIS_CFG)
    with pytest.raises(RuntimeError, match="before the particles were prepared"):
        bath._ensure_madnis(torch.device("cpu"))


def test_unknown_and_duplicate_conditions_raise():
    proc = _cond_proc(torch.zeros(2, 0))
    with pytest.raises(ValueError, match="unknown madnis flow condition"):
        FlowCondition(["logx"], proc)
    with pytest.raises(ValueError, match="duplicate"):
        FlowCondition(["y1", "y1"], proc)


# --------------------------------------------------------------------------- prefix independence


def test_two_flows_independent():
    """Two madnis-enabled terms in one bath build without a prefix collision and have distinct params."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p = _learned_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(4, 0))  # the flow build reads the march's control points off the particle

    class _TwoProc(Bath):
        def __init__(self, particles, madnis):
            super().__init__(particles, mP=1e10, mass0=1.0, madnis=madnis)
            procs = [  # same arity (=> same D) so the two flows are directly comparable
                _PosLambdaCollision(idxs_in=(0, 0), idxs_out=(0, 0), particles=particles),
                _PosLambdaCollision(idxs_in=(0, 0), idxs_out=(0, 0), particles=particles),
            ]
            self.process_list = procs
            self.process_list_by_particle = {0: procs}

    bath = _TwoProc([p], MADNIS_CFG)
    bath._ensure_madnis(torch.device("cpu"))  # builds without a prefix-collision ValueError
    f0, f1 = bath.process_list[0]._flow_fwd, bath.process_list[1]._flow_fwd
    assert f0 is not None and f1 is not None
    # independent random inits: the sorted parameter vectors differ (names carry distinct prefixes)
    v0 = torch.sort(torch.cat([p.flatten() for p in f0.parameters()])).values
    v1 = torch.sort(torch.cat([p.flatten() for p in f1.parameters()])).values
    assert v0.numel() == v1.numel() and not torch.allclose(v0, v1)
