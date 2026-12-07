"""beans/madnis.py: the unit-cube map, unbiased flowed draws and the scores they train on."""

import math

import pytest
import torch

from beans.madnis import (
    map_from_unit,
    map_to_unit,
)
from beans.particle import EquilibriumParticle

from ..conftest import direct_particle
from .conftest import MADNIS_CFG, madnis_bath
from .test_bath import channel_log_density


def _perturb(bath, scale, seed=11):
    """Move every built flow off its identity init."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, flow in bath.madnis._channel_flows():
            for t in flow.flow_fwd.global_params.values():
                t.add_(scale * torch.randn(t.shape, generator=g, dtype=t.dtype))


def _built_bath(
    particles, idxs_in=(0, 0), idxs_out=(0, 0, 0), perturb=True, backward=False, flows=1, rows=6
):
    """A madnis bath with its flows built (flows 2: the backward channel's too); perturb moves
    them off their identity init; backward turns on each view's backward channel."""
    if not isinstance(particles, (list, tuple)):
        particles = [particles]
    for p in particles:
        p.prepare(torch.zeros(rows, 0))
    cfg = dict(MADNIS_CFG, backward=flows == 2)
    bath = madnis_bath(list(particles), idxs_in, idxs_out, madnis=cfg)
    bath.set_reverse_sampling(backward, backward)
    bath.madnis.build(torch.device("cpu"))
    if perturb:
        _perturb(bath, 0.05)
    return bath


@pytest.mark.parametrize(
    "factory",
    [
        lambda: direct_particle(mass=0.0, statistics="bose"),
        lambda: direct_particle(mass=1.3, statistics="fermi"),
        lambda: EquilibriumParticle(mass=1.0, statistics="fermi", temperature=1.0, dofs=1),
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


def test_unbiased():
    """A non-identity flow leaves the step term unbiased: on and off agree within 6 sigma."""
    p = direct_particle(mass=1.0, statistics="bose")
    p.prepare(torch.zeros(6, 0))
    torch.manual_seed(0)
    y1, _ = p.sample(1)

    torch.manual_seed(1)
    off = madnis_bath([p], (0, 0), (0, 0, 0)).get_collision_step_term(y1, 800)
    torch.manual_seed(2)
    on = _built_bath(p).get_collision_step_term(y1, 800)
    combined = (off.std**2 + on.std**2).sqrt()
    assert torch.isfinite(on.step_term).all()
    assert ((on.step_term - off.step_term).abs() < 6 * combined).all()


CHARTS = [
    ((1.0,), (0, 0), (0, 0, 0)),
    ((3.0, 0.2), (0,), (1, 1, 1)),
    ((0.5, 3.0), (0, 0), (1,)),
]


@torch.no_grad()
@pytest.mark.parametrize("masses, idxs_in, idxs_out", CHARTS)
def test_flowed_channels_round_trip_and_score_their_draws(masses, idxs_in, idxs_out):
    """Every channel's chart has 3 n - 8 columns (a decay's forward one 3 n - 7); under a perturbed
    flow its draws map back to their own chart coordinates (Channel.log_density) and weigh
    1 / (g q_flow / q_base) there (score_coords), the density the two-channel weight reads."""
    particles = [direct_particle(mass=m, statistics="bose") for m in masses]
    bath = _built_bath(particles, idxs_in, idxs_out, backward=True, flows=2, rows=4)
    _perturb(bath, 0.1, seed=3)
    term = bath.process_list[0]
    y1 = torch.tensor([0.3, 1.0, 2.5, 6.0]).unsqueeze(-1)
    n = 3 * (len(idxs_in) + len(idxs_out)) - 8
    flows = [None, None] if term.madnis is None else term.madnis.flows
    checked = 0
    for chan, flow in zip(term.channels, flows, strict=True):
        assert chan.dim == n + (not chan.T)
        if flow is None:
            assert not chan.flowable
            continue
        torch.manual_seed(4)
        draw = chan.draw(300, y1, flow)
        v, log_flow = draw.coords
        ok = draw.det > 0
        assert ok.float().mean() > 0.1
        log_g, v_back, log_base = chan.log_density(draw.p, y1, term._leg_values(draw.p)[1], True)
        assert (v_back - v)[ok].abs().max() < 1e-7
        _, log_flow_at = flow.score_coords(y1, v_back, ok)
        assert (log_flow_at[ok] != log_base[ok]).any()  # the perturbation reached the flow
        torch.testing.assert_close(log_flow_at[ok], log_flow[ok], rtol=1e-8, atol=1e-8)
        log_q = log_g + log_flow_at - log_base
        torch.testing.assert_close(log_q[ok], -draw.det.log()[ok], rtol=1e-7, atol=1e-7)
        checked += 1
    assert checked == sum(c.flowable for c in term.channels)


@pytest.mark.parametrize("flows", [1, 2])
def test_two_channel_flows_are_unbiased_and_bounded(flows):
    """Perturbed flows (forward alone, or both) leave the two-channel step term unbiased against
    the flow-free draw; with a flow-free backward channel no draw weighs more than N/n_B over it."""
    p = direct_particle(mass=1.0, statistics="bose")
    p.prepare(torch.zeros(6, 0))
    torch.manual_seed(0)
    y1, _ = p.sample(1)
    idxs_in, idxs_out = (0, 0), (0, 0, 0)
    plain = madnis_bath([p], idxs_in, idxs_out)
    plain.set_reverse_sampling(True, True)
    torch.manual_seed(1)
    off = plain.get_collision_step_term(y1, 1600)
    bath = _built_bath(p, idxs_in, idxs_out, backward=True, flows=flows)
    assert len(dict(bath.madnis._channel_flows())) == flows
    torch.manual_seed(2)
    on = bath.get_collision_step_term(y1, 1600)
    combined = (off.std**2 + on.std**2).sqrt()
    assert torch.isfinite(on.step_term).all()
    assert ((on.step_term - off.step_term).abs() < 6 * combined).all()
    if flows == 1:
        proc = bath.process_list[0]
        with torch.no_grad():
            draw = proc.sample_inner(400, y1.reshape(-1, 1))
            n_b = proc.strata(400)[1]
            g_b = channel_log_density(proc, 1, draw.p, y1.reshape(-1, 1)).exp()
        kept = draw.det > 0
        assert (draw.det * g_b)[kept].max() <= 400 / n_b * (1 + 1e-9)


@pytest.mark.parametrize("flows", [1, 2])
def test_two_channel_pool_scores_the_mixture_and_trains_every_flow(flows):
    """The flows train on the density each pooled draw came from: on a two-channel draw with
    first events, the recorded log q is the draw's own 1/det, and training_step's mixture (each
    flowed channel's share + jac + score, plus the flow-free channels' fixed part) reproduces
    it; one step moves every flow."""
    p = direct_particle(mass=1.0, statistics="bose")
    bath = _built_bath(p, (0, 0, 0), (0, 0), backward=True, flows=flows)
    proc, m = bath.process_list[0], bath.process_list[0].madnis
    n = 64
    torch.manual_seed(3)
    with torch.no_grad():
        y, rows = bath.draw_outer(0)
        y1 = y.reshape(-1, 1)
        mask = rows.proc == 0
        draw = proc.sample_inner(n, y1, (mask, rows.events[0]))
        log_q, flowed, fixed = m._draw
        cond = m.lead.condition_columns(y1).expand(-1, n, -1).reshape(-1, m.lead.condition_dim)
        kept = draw.det > 0
        row = torch.arange(6).repeat_interleave(n)
        terms = [
            share + jac.reshape(-1) + m.flows[c].score(v.reshape(-1, v.shape[-1]), cond, row)
            for c, v, jac, share in flowed
        ]
        if fixed is not None:
            terms.append(fixed.reshape(-1))
        trained = torch.logsumexp(torch.stack(terms), dim=0).view(6, n)
    assert (mask & ~draw.failed).any() and kept.any()  # first events made it into the pool
    assert len(flowed) == flows and (fixed is None) == (flows == 2)
    torch.testing.assert_close(log_q[kept], -draw.det.log()[kept], rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(trained[kept], log_q[kept], rtol=1e-7, atol=1e-7)

    if flows == 1 and fixed is not None:  # as if the flow could not reach every 4th draw: its
        c, v, jac, share = flowed[0]  # term there is 0, the draw still trains the rest
        jac[:, ::4] = -math.inf
        m._draw = (log_q, [(c, v, jac, share)], fixed)
    before = [f.state_dict() for f in m.flows if f is not None]
    m.finish_stash(proc.integrands(y1, draw)["net"], y1, torch.ones(6, 1), torch.ones(6))
    assert float(m.stash.masked) == pytest.approx(float((~kept).float().mean()))
    out = bath.madnis.training_step()
    assert out and all(math.isfinite(d["gnorm"]) for d in out.values() if d is not None)
    after = [f.state_dict() for f in m.flows if f is not None]
    for b, a in zip(before, after, strict=True):
        assert any((b[k] != a[k]).any() for k in b)
