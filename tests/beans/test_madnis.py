"""beans/madnis.py: unit-cube map, flow layout, unbiasedness, score identity and online training."""

import math

import pytest
import torch

import beans.bath as bath_mod
from beans.bath import CollisionTerm
from beans.madnis import (
    TrainStash,
    apply_function,
    flow_layout,
    map_from_unit,
    map_to_unit,
    unit_map_scale,
)
from beans.particle import EquilibriumParticle

from ..conftest import direct_particle
from .conftest import MADNIS_CFG, madnis_bath


def _built_bath(p, idxs_out=(0, 0, 0), perturb=True, **kwargs):
    """A madnis bath with its flows built; perturb moves the flow off its identity init."""
    bath = madnis_bath([p], (0, 0), idxs_out, madnis=MADNIS_CFG, **kwargs)
    bath.madnis.build(torch.device("cpu"))
    if perturb:
        g = torch.Generator().manual_seed(11)
        with torch.no_grad():
            for proc in bath.process_list:
                for t in proc.madnis.flow_fwd.global_params.values():
                    t.add_(0.05 * torch.randn(t.shape, generator=g, dtype=t.dtype))
    return bath


def _flow_proc():
    """A built madnis 2->3 term on a one-row unconditional particle."""
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))
    return _built_bath(p, perturb=False).process_list[0]


def _stash(proc, n_train, seed):
    torch.manual_seed(seed)
    v = torch.rand(n_train, proc.madnis.dim)
    cond = 2 * torch.rand(n_train, proc.madnis.condition_dim) - 1
    row = torch.zeros(n_train, dtype=torch.long)  # condition width 0: the row narrowing ignores it
    return TrainStash(v, proc.madnis.score(v, cond, row).detach(), cond, row, 0.5, 0.0)


# --------------------------------------------------------------------------- unit-cube map


@pytest.mark.parametrize(
    "factory",
    [
        lambda: direct_particle(mass=0.0, is_boson=True),
        lambda: direct_particle(mass=1.3, is_boson=False),
        lambda: EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1),
    ],
    ids=["learned-massless-boson", "learned-massive-fermion", "equilibrium"],
)
def test_unit_map_roundtrip_and_log_det(factory):
    """y -> u -> y round-trips, inverse log-det exactly negated, log-det matches finite diff."""
    particle = factory()
    ns = 6
    particle.prepare(torch.zeros(ns, getattr(particle, "condition_dim", 0) or 0))
    y = torch.linspace(0.05, 8.0, 40).unsqueeze(0).expand(ns, -1).clone()

    u, ld_to = map_to_unit(particle, y)
    assert (u > 0).all() and (u < 1).all()
    y_back, ld_from = map_from_unit(particle, u)
    torch.testing.assert_close(y_back, y, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(ld_from, -ld_to, rtol=1e-8, atol=1e-8)

    h = 1e-6
    du = (map_to_unit(particle, y + h)[0] - map_to_unit(particle, y - h)[0]) / (2 * h)
    torch.testing.assert_close(ld_to, du.abs().log(), rtol=1e-4, atol=1e-4)


def test_unit_map_far_tail():
    """Extremes stay finite in (0, 1); the round trip is exact below -log(eps)/b, lossy above."""
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))
    u, ld_to = map_to_unit(p, torch.tensor([[1e-12, 1e3]]))
    assert torch.isfinite(u).all() and torch.isfinite(ld_to).all()
    assert (u > 0).all() and (u < 1).all()
    y_back, ld_from = map_from_unit(p, u.clamp(1e-12, 1 - 1e-12))
    assert torch.isfinite(y_back).all() and torch.isfinite(ld_from).all()

    z_cut = -math.log(torch.finfo(torch.float64).eps) / float(unit_map_scale(p))
    for z, lossy in ((0.3 * z_cut, False), (1.2 * z_cut, True)):  # z = kinetic energy / T
        y = torch.tensor([[z * (z + 2.0)]]).sqrt()
        y_back, _ = map_from_unit(p, map_to_unit(p, y)[0])
        rel = float(((y_back - y) / y).abs().max())
        assert (rel > 1e-3) if lossy else (rel < 1e-12), f"z={z}: rel={rel:.3e}"


def test_dynamic_map_params_track_a_mixture_shift():
    """A rate-channel shift changes E[z], so the map scale b = 1/E[z] must track it."""
    p = direct_particle(mass=0.0, is_boson=True)
    p.prepare(torch.zeros(4, 0))
    b_before = unit_map_scale(p)
    gen = p.generator.mixture
    with torch.no_grad():  # raise every rate: E[z] shrinks, b grows
        gp = p.net.generator_params
        raw = gp.reshape(*gp.shape[:-1], gen.n_dist, gen.CHANNELS).clone()
        raw[..., 1] += 0.5
        gp.copy_(raw.reshape(gp.shape))
    p.prepare(torch.zeros(4, 0))
    assert (unit_map_scale(p) > b_before).all()


# --------------------------------------------------------------------------- sampling


@pytest.mark.parametrize("idxs_out", [(0, 0), (0, 0, 0)], ids=["2to2", "2to3"])
def test_unbiased(idxs_out):
    """A non-identity flow leaves the step term unbiased: on and off agree within 6 sigma."""
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(6, 0))
    torch.manual_seed(0)
    y1, _ = p.sample(1)

    torch.manual_seed(1)
    off = madnis_bath([p], (0, 0), idxs_out).get_collision_step_term(y1, 800)
    torch.manual_seed(2)
    on = _built_bath(p, idxs_out).get_collision_step_term(y1, 800)
    combined = (off.std**2 + on.std**2).sqrt()
    assert torch.isfinite(on.step_term).all()
    assert ((on.step_term - off.step_term).abs() < 6 * combined).all()


def test_flow_layout_drops_exactly_one_gauge_azimuth():
    """The first free leg's azimuth is never flowed; every other column is used exactly once."""
    for idxs_in, idxs_out, dim in (
        ((0, 0), (0, 0), 4),
        ((0, 0), (0, 0, 0), 7),
        ((0, 0, 0), (0, 0, 0), 10),
    ):
        proc = CollisionTerm(idxs_in=idxs_in, idxs_out=idxs_out, particles=[direct_particle()])
        legs, randoms, flow_dim = flow_layout(proc)
        assert dim == flow_dim
        assert legs[0][2] is None and all(leg[2] is not None for leg in legs[1:])
        used = [col for leg in legs for col in leg if col is not None]
        used += list(range(randoms.start, randoms.stop))
        assert sorted(used) == list(range(dim))


def test_the_gauge_azimuth_cannot_reach_the_integrand(monkeypatch):
    """Two frozen gauge azimuths leave the estimator bit-identical under a non-identity flow."""
    real_angles = bath_mod.sample_spherical_angles
    p = direct_particle(mass=1.0)
    p.prepare(torch.zeros(6, 0))
    torch.manual_seed(0)
    y1, _ = p.sample(1)
    bath = _built_bath(p, (0, 0))  # one bath: madspace's own init is unseeded

    def step_term_at(phi_value):
        def fixed_phi(shape, device=None, dtype=None):
            phi, theta = real_angles(shape, device, dtype)
            return torch.full_like(phi, phi_value), theta

        monkeypatch.setattr(bath_mod, "sample_spherical_angles", fixed_phi)
        torch.manual_seed(5)
        return bath.get_collision_step_term(y1, 128).step_term

    torch.testing.assert_close(step_term_at(0.3), step_term_at(2.1), rtol=1e-12, atol=0)


def test_score_matches_log_q_sample():
    """The recorded draw's log_q equals score() at its v under a non-identity flow."""
    torch.manual_seed(0)
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))  # one row broadcasts against the flat draw rows
    y1, _ = p.sample(1)
    proc = _built_bath(p).process_list[0]
    with torch.no_grad():
        proc.sample_phase_space(128, y1)
        v, log_q, cond = proc.madnis._draw
        row = torch.zeros(cond.shape[0], dtype=torch.long)
        score = proc.madnis.score(v.reshape(-1, proc.madnis.dim), cond, row)
    assert cond.shape == (score.shape[0], 1)  # y1-conditioned by default
    torch.testing.assert_close(score, log_q.reshape(-1), rtol=1e-9, atol=1e-9)
    assert torch.isfinite(score.exp()).all() and (score.exp() > 0).all()


def test_y1_condition_columns_are_bounded_and_monotone():
    """The y1 column is strictly increasing in y1 and lies in (-1, 1): the subnets see it raw."""
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(6, 0))
    proc = _built_bath(p, (0, 0), perturb=False).process_list[0]
    y1 = torch.logspace(-2, 1.5, 6).reshape(-1, 1)
    cols = proc.madnis.condition_columns(y1).reshape(-1)
    assert cols.shape == (6,) and (cols > -1).all() and (cols < 1).all()
    assert (cols.diff() > 0).all()


# --------------------------------------------------------------------------- training


def test_train_size_counts_inner_samples_per_outer_row():
    """train_nsamples is per outer row, blind to nsamples, capped by the pool and floored at 2."""
    sampler = _flow_proc().madnis
    sampler.train_nsamples = 3
    assert sampler.train_size((16, 1000)) == 48
    assert sampler.train_size((16, 250)) == 48
    assert sampler.train_size((16, 2)) == 32
    assert sampler.train_size((1, 5)) == 3
    sampler.train_nsamples = 1
    assert sampler.train_size((1, 5)) == 2


def test_det_fwd_inv_roundtrip_survives_a_training_update():
    """fwd and inv share parameter storage, so det_fwd(u)*det_inv(fwd(u)) == 1 after an update."""
    proc = _flow_proc()
    m = proc.madnis
    m.stash = _stash(proc, 24, seed=10)
    m.train_step()

    u = torch.rand(8, m.dim)
    cond = 2 * torch.rand(8, m.condition_dim) - 1
    v_fwd, det_fwd = apply_function(m.flow_fwd, u, cond)
    _, det_inv = apply_function(m.flow_inv, v_fwd, cond)
    torch.testing.assert_close(det_fwd * det_inv, torch.ones_like(det_fwd), rtol=1e-6, atol=1e-8)


def _rho_march_proc(n_rows=4):
    """A term whose particle sits at the multi-row condition a conditional march prepares."""
    condition = torch.linspace(-1.0, 1.0, n_rows).unsqueeze(-1)
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(condition)
    return _built_bath(p, (0, 0), perturb=False).process_list[0], condition


def test_i_rest_gather_matches_each_rows_control_point():
    """Inside i_rest_prepared each i_rest particle sits at its training row's control point."""
    proc, condition = _rho_march_proc()
    row = torch.tensor([2, 0, 3, 0, 1])
    with proc.madnis.i_rest_prepared(row):
        torch.testing.assert_close(proc.particles[0].condition, condition[row], rtol=0, atol=0)
    torch.testing.assert_close(proc.particles[0].condition, condition, rtol=0, atol=0)

    plain = _flow_proc()  # no control points: narrowed to one row
    with plain.madnis.i_rest_prepared(torch.zeros(5, dtype=torch.long)):
        assert plain.particles[0].condition.shape[0] == 1


def test_training_step_on_a_rho_conditional_march():
    """On a conditional march one update moves only the flow, reports ess and restores the state."""
    proc, condition = _rho_march_proc()
    assert proc.madnis.n_condition == 1 and proc.madnis.condition_dim == 2
    p = proc.particles[0]
    torch.manual_seed(21)
    y1 = p.sample(1)[0].reshape(-1, 1)
    integrand = proc.collision_contribution(24, y1=y1)["net"]
    proc.madnis.finish_stash(integrand, y1, torch.full((4, 1), 2.0))
    stash = proc.madnis.stash
    torch.testing.assert_close(stash.cond[:, 1:], condition[stash.row], rtol=0, atol=0)

    df_params = [q for q in p.parameters() if q.requires_grad]
    assert df_params
    for q in df_params:
        q.grad = None
    gp = proc.madnis.flow_inv.global_params
    before = {n: gp[n].detach().clone() for n in gp}
    diag = proc.madnis.train_step()

    assert set(diag) == {"gnorm", "ess", "masked"}  # the keys telemetry and pretrain read
    assert diag["gnorm"] > 0.0 and diag["ess"] == stash.pool_ess
    assert proc.madnis.stash is None
    assert any(not torch.equal(gp[n].detach(), before[n]) for n in gp)
    assert all(q.grad is None or float(q.grad.abs().sum()) == 0.0 for q in df_params)
    torch.testing.assert_close(p.condition, condition, rtol=0, atol=0)


def test_stash_law_is_scale_free_and_counts_masked_events():
    """The training law ignores the integrand's scale, even where c's squares would underflow;
    non-finite events drop out of it and are reported as a pool fraction."""
    proc, _ = _rho_march_proc()
    torch.manual_seed(21)
    y1 = proc.particles[0].sample(1)[0].reshape(-1, 1)
    integrand = proc.collision_contribution(24, y1=y1)["net"].clone()
    denom = torch.full((4, 1), 2.0)
    ess = []
    for scale in (1.0, 1e-150):
        proc.madnis.finish_stash(scale * integrand, y1, denom)
        ess.append(proc.madnis.stash.pool_ess)
    assert ess[1] == pytest.approx(ess[0], rel=1e-12)
    integrand.reshape(-1)[:3] = math.nan
    proc.madnis.finish_stash(integrand, y1, denom)
    assert proc.madnis.stash.masked == pytest.approx(3 / integrand.numel())


@pytest.mark.parametrize("built", [False, True])
def test_madnis_state_roundtrip_reproduces_scores(built):
    """A saved state loaded before or after the lazy build scores fixed v identically."""
    p = direct_particle(mass=1.0, is_boson=True)
    p.prepare(torch.zeros(1, 0))
    src = _built_bath(p, perturb=False)
    proc = src.process_list[0]
    stash = _stash(proc, 12, seed=4)
    proc.madnis.stash = stash
    proc.madnis.train_step()  # move off identity

    dst = madnis_bath([p], (0, 0), (0, 0, 0), madnis=MADNIS_CFG)
    if built:
        dst.madnis.build(torch.device("cpu"))
    dst.madnis.load_state_dict(src.madnis.state_dict())
    dst.madnis.build(torch.device("cpu"))  # a no-op on built flows
    torch.testing.assert_close(
        dst.process_list[0].madnis.score(stash.v, stash.cond, stash.row),
        proc.madnis.score(stash.v, stash.cond, stash.row),
        rtol=1e-12,
        atol=1e-12,
    )
