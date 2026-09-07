"""MadNIS importance-sampling flow: unit-cube transforms, unbiasedness, and the score identity.

Kept light (no march / no heavy e2e): tiny flows, small batches. The plain-path byte-identity is
covered by test_collision_step_term.py's exact-equality tests, which run the madnis=None branch, so
here we only assert that the off path builds no flow.
"""

import math

import pytest
import torch
from omegaconf import OmegaConf

import beans.bath as bath_mod
from beans.bath import CollisionTerm
from beans.madnis import FlowCondition, FlowLayout
from beans.particle import EquilibriumParticle

from ..conftest import direct_particle
from .conftest import (
    MADNIS_CFG,
    ConstAmpCollision,
    MockBath,
    PosLambdaCollision,
    madnis_bath,
)

# --------------------------------------------------------------------------- transforms


def _check_transform(particle, ns=6):
    particle.prepare(torch.zeros(ns, getattr(particle, "condition_dim", 0) or 0))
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


def test_transform_learned_massless_boson():
    _check_transform(direct_particle(mass=0.0, is_boson=True))


def test_transform_learned_massive_fermion():
    _check_transform(direct_particle(mass=1.3, is_boson=False))


def test_transform_equilibrium_massive():
    # an equilibrium species has no mixture to fit the scale to, so it keeps the reference b = 1
    _check_transform(EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1))


def test_transform_clamps_extremes():
    p = direct_particle(mass=0.0)
    p.prepare(torch.zeros(1, 0))
    y = torch.tensor([[1e-12, 1e3]])
    u, ld_to = p.map_to_unit(y)
    assert torch.isfinite(u).all() and torch.isfinite(ld_to).all()
    assert (u > 0).all() and (u < 1).all()
    y_back, ld_from = p.map_from_unit(u.clamp(1e-12, 1 - 1e-12))
    assert torch.isfinite(y_back).all() and torch.isfinite(ld_from).all()


def test_dynamic_map_params_track_a_mixture_shift():
    # a rate-channel shift changes E[z] -> the map scale b = 1/E[z] must track it
    p = direct_particle(mass=0.0, is_boson=True)
    p.prepare(torch.zeros(4, 0))
    b_before = p.unit_map_scale
    gen = p.generator.mixture
    with torch.no_grad():  # raise every rate -> shrinks E[z] -> raises b=1/E[z]
        gp = p.net.generator_params
        raw = gp.reshape(*gp.shape[:-1], gen.n_dist, gen.CHANNELS).clone()
        raw[..., 1] += 0.5
        gp.copy_(raw.reshape(gp.shape))
    p.prepare(torch.zeros(4, 0))
    assert (p.unit_map_scale > b_before).all()


def test_equilibrium_particle_keeps_the_reference_scale():
    # no Gamma mixture -> no moment to fit b to; prepare() must leave the reference b = 1 rather
    # than a stale scale from another species
    p = EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1)
    p.prepare(torch.zeros(4, 0))
    torch.testing.assert_close(p.unit_map_scale, torch.ones(1))


# --------------------------------------------------------------------------- wiring / off-path


def test_off_path_builds_no_flow():
    torch.manual_seed(0)
    p = direct_particle()
    bath = madnis_bath([p], madnis=None)
    p.prepare(torch.zeros(6, 0))
    y1, _ = p.sample(1)

    torch.manual_seed(3)
    a = bath.get_collision_step_term(y1, 64)
    assert bath.process_list[0].madnis is None  # nothing constructed when disabled
    torch.manual_seed(3)
    b = bath.get_collision_step_term(y1, 64)
    torch.testing.assert_close(a.step_term, b.step_term, rtol=0, atol=0)  # deterministic


def test_disabled_flag_is_off():
    p = direct_particle()
    bath = madnis_bath([p], madnis=OmegaConf.merge(MADNIS_CFG, {"enabled": False}))
    assert not bath.madnis.enabled


# --------------------------------------------------------------------------- unbiasedness


def _unbiased(idxs_in, idxs_out):
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(6, 0))
    torch.manual_seed(0)
    y1, _ = p.sample(1)

    torch.manual_seed(1)
    off = madnis_bath([p], idxs_in, idxs_out, madnis=None).get_collision_step_term(
        y1, 800, accumulate=1
    )
    torch.manual_seed(1)
    on = madnis_bath([p], idxs_in, idxs_out, madnis=MADNIS_CFG).get_collision_step_term(
        y1, 800, accumulate=1
    )
    combined = (off.std**2 + on.std**2).sqrt()
    assert ((on.step_term - off.step_term).abs() < 6 * combined).all()
    assert torch.isfinite(on.step_term).all()


def test_unbiased_2to2():
    _unbiased((0, 0), (0, 0))


def test_unbiased_2to3():
    _unbiased((0, 0), (0, 0, 0))  # number-changing channel


# --------------------------------------------------------------------------- gauge fixing


def test_get_Lambda_is_rotation_invariant():
    """The premise the gauge-fixed parametrization rests on (madnis.FlowLayout): the integrand is a
    function of |p| and invariants only, so rotating the whole configuration changes nothing, which
    is what makes pinning the observed leg to +z a free choice. If a species ever reads momentum
    components, this is the test that catches it."""
    p = direct_particle(mass=1.0)
    p.prepare(torch.zeros(4, 0))
    torch.manual_seed(0)
    y1, _ = p.sample(1)
    proc = madnis_bath([p], (0, 0), (0, 0), cls=ConstAmpCollision).process_list[0]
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
        ((0, 0), (0, 0), 4),  # 2->2, one below the naive 5
        ((0, 0), (0, 0, 0), 7),  # 2->3
        ((0, 0, 0), (0, 0, 0), 10),  # 3->3
    ):
        proc = CollisionTerm(idxs_in=idxs_in, idxs_out=idxs_out, particles=[direct_particle()])
        lay = FlowLayout.of(proc)
        assert dim == lay.dim
        assert lay.legs[0][2] is None and all(leg[2] is not None for leg in lay.legs[1:])
        used = [col for leg in lay.legs for col in leg if col is not None]
        used += list(range(lay.randoms.start, lay.randoms.stop))
        assert sorted(used) == list(range(dim))  # a partition: no column reused or skipped


def test_the_gauge_azimuth_cannot_reach_the_integrand():
    """Freezing the gauge azimuth at two different values, everything else identical, must leave
    the estimator bit-identical. The flow is deliberately non-identity, so this also proves the
    column really is excluded from the flow's input; an identity flow would pass either way."""
    real_angles = bath_mod.sample_spherical_angles
    p = direct_particle(mass=1.0)
    p.prepare(torch.zeros(6, 0))
    torch.manual_seed(0)
    y1, _ = p.sample(1)
    # one bath: madspace's own parameter init is unseeded, so two flows are never comparable
    bath = madnis_bath([p], (0, 0), (0, 0), madnis=MADNIS_CFG)
    bath.madnis.build(y1.device)
    g = torch.Generator().manual_seed(11)  # a flow that actually moves the cube
    with torch.no_grad():
        for t in bath.process_list[0].madnis.flow_fwd.global_params.values():
            t.add_(0.05 * torch.randn(t.shape, generator=g, dtype=t.dtype))

    def step_term_at(phi_value):
        def fixed_phi(shape, device=None, dtype=None):
            phi, theta = real_angles(shape, device, dtype)
            return torch.full_like(phi, phi_value), theta

        bath_mod.sample_spherical_angles = fixed_phi
        try:
            torch.manual_seed(5)
            return bath.get_collision_step_term(y1, 128).step_term
        finally:
            bath_mod.sample_spherical_angles = real_angles

    torch.testing.assert_close(step_term_at(0.3), step_term_at(2.1), rtol=1e-12, atol=0)


def test_equilibrium_stationary_with_flow():
    """Exact equilibrium => Lambda=0 for any proposal => step term ~ 0 even with the flow on."""
    torch.manual_seed(0)
    p = EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1)
    bath = madnis_bath([p], madnis=MADNIS_CFG, cls=ConstAmpCollision)
    p.prepare(torch.zeros(8, 0))
    y1, _ = p.sample(1)
    out = bath.get_collision_step_term(y1, 256)
    g_scale = (y1.reshape(-1) ** 2 * p.get_f(y1).reshape(-1)).abs().max()
    assert out.step_term.abs().max() < 1e-6 * g_scale


# --------------------------------------------------------------------------- score


def test_score_matches_log_q_sample():
    """The stashed log_q equals MadnisSampler.score at the stashed v (the score identity)."""
    torch.manual_seed(0)
    p = direct_particle(mass=1.0, is_boson=True)
    train = OmegaConf.merge(MADNIS_CFG.training, {"enabled": True})
    bath = madnis_bath(
        [p], (0, 0), (0, 0, 0), madnis=OmegaConf.merge(MADNIS_CFG, {"training": train})
    )
    p.prepare(torch.zeros(1, 0))  # shape[0]=1 broadcasts against the flat stash rows
    y1, _ = p.sample(1)
    proc = bath.process_list[0]
    bath.madnis.build(y1.device)
    proc.madnis.train_denom = torch.ones(1, 1)  # arming needs the bath's 2*E1*H; only log_q matters
    with torch.no_grad():
        proc.sample_phase_space(128, y1)
        stash = proc.madnis.stash
        score = proc.madnis.score(stash.v, stash.cond)
    assert stash.cond.shape == (stash.v.shape[0], 1)  # y1-conditioned by default
    torch.testing.assert_close(score, stash.log_q, rtol=1e-9, atol=1e-9)
    assert torch.isfinite(score.exp()).all() and (score.exp() > 0).all()


def test_unit_map_truncates_the_far_tail_at_its_own_scale():
    """u = 1-exp(-b*z) clamps at 1-eps, so every z past -log(eps)/b collapses onto the same u and
    the y <-> u round trip loses the value there. A [0,1] spline cannot undo that: the base map
    alone owns the tail exponent. The ceiling moves with the fitted scale, which is the whole
    content of the knob, so probe it relative to b rather than at a fixed z."""
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))
    z_cut = -math.log(torch.finfo(torch.float64).eps) / float(p.unit_map_scale)
    for z, lossy in ((0.3 * z_cut, False), (1.2 * z_cut, True)):  # z = kinetic energy / T
        y = torch.tensor([[z * (z + 2.0)]]).sqrt()
        u, _ = p.map_to_unit(y)
        y_back, _ = p.map_from_unit(u)
        rel = float(((y_back - y) / y).abs().max())
        assert (rel > 1e-3) if lossy else (rel < 1e-12), f"z={z}: rel={rel:.3e}"


# --------------------------------------------------------------------------- conditioning


def _cond_proc(condition):
    """A madnis term whose particle is prepared at `condition` (the march's control points)."""
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(condition)
    bath = madnis_bath([p], (0, 0), (0, 0), madnis=MADNIS_CFG)
    bath.madnis.build(torch.device("cpu"))
    return bath.process_list[0]


def test_condition_set_follows_the_march():
    """y1 always; condition only when the march carries control points, with no config knob."""
    proc = _cond_proc(torch.zeros(4, 0))
    assert proc.madnis is not None and proc.madnis.condition.dim == 1
    assert repr(proc.madnis.condition) == "[y1:1,condition:0]"

    condition_proc = _cond_proc(torch.zeros(4, 2))  # a 2-wide condition-conditional march
    assert condition_proc.madnis.condition.dim == 3
    assert repr(condition_proc.madnis.condition) == "[y1:1,condition:2]"


def test_y1_condition_columns_are_bounded_and_monotone():
    """The y1 column must be strictly increasing in y1 and live in (-1, 1) -- the flow's subnets
    see it raw."""
    proc = _cond_proc(torch.zeros(6, 0))
    y1 = torch.logspace(-2, 1.5, 6).reshape(-1, 1)
    cols = FlowCondition(proc).columns(y1).reshape(-1)
    assert cols.shape == (6,) and (cols > -1).all() and (cols < 1).all()
    assert (cols.diff() > 0).all()


def test_flow_build_before_prepare_raises():
    """The condition set is frozen at build time, so an unprepared particle (unknown control-point
    width) must fail loudly instead of silently shipping a y1-only flow into a condition march."""
    bath = madnis_bath([direct_particle()], (0, 0), (0, 0), madnis=MADNIS_CFG)
    with pytest.raises(RuntimeError, match="built before prepare"):
        bath.madnis.build(torch.device("cpu"))


# --------------------------------------------------------------------------- prefix independence


def test_two_flows_independent():
    """Two madnis terms in one bath build without a prefix collision and have distinct params."""
    torch.manual_seed(0)
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(4, 0))  # the flow build reads the march's control points off the particle

    # same arity (=> same D) so the two flows are directly comparable
    bath = MockBath([p], madnis=MADNIS_CFG, cls=[PosLambdaCollision, PosLambdaCollision])
    bath.madnis.build(torch.device("cpu"))  # builds without a prefix-collision ValueError
    f0, f1 = bath.process_list[0].madnis.flow_fwd, bath.process_list[1].madnis.flow_fwd
    assert f0 is not None and f1 is not None
    # independent random inits: the sorted parameter vectors differ (names carry distinct prefixes)
    v0 = torch.sort(torch.cat([p.flatten() for p in f0.parameters()])).values
    v1 = torch.sort(torch.cat([p.flatten() for p in f1.parameters()])).values
    assert v0.numel() == v1.numel() and not torch.allclose(v0, v1)
