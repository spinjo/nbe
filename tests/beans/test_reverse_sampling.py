"""collision.reverse_sampling (PHASESPACE.md, U2): the reverse rows' density against their sampler,
and the step term's row integrals against those from rows of the outer law alone."""

import math

import pytest
import torch

from beans.bath import Bath, Reaction, _leg_log_density, _mixture_shares
from beans.particle import tilt_weight

from ..conftest import direct_particle, mlp_particle
from .conftest import MADNIS_CFG


class _Amp(Reaction):
    def get_amplitude(self, p):
        return torch.ones_like(p[..., 0, 0])


class _TAmp(Reaction):
    """|M|^2 = mean of 1/(1 + (t/2)^2) over (in, out) leg pairs: t-dependent, symmetric in
    identical legs and under in <-> out, as the 3 C3 + 2 C2 decomposition needs."""

    def get_amplitude(self, p):
        n_in, out = len(self.idxs_in), 0.0
        for i in range(n_in):
            for j in range(n_in, p.shape[-2]):
                d = p[..., i, :] - p[..., j, :]
                t = d[..., 0] ** 2 - d[..., 1:].square().sum(-1)
                out = out + 1.0 / (1.0 + (t / 2.0) ** 2)
        return out / (n_in * (p.shape[-2] - n_in))


class _LegsBath(Bath):
    """One reaction per (idxs_in, idxs_out) up to its reversal, observed on species 0
    (Bath.set_reactions); constant |M|^2 unless given."""

    def __init__(self, particles, procs, madnis=None, amp=_Amp):
        super().__init__(particles, mP=1e3, mass0=1.0, madnis=madnis)
        reactions, seen = [], set()
        for a, b in procs:
            key = frozenset(
                [(tuple(sorted(a)), tuple(sorted(b))), (tuple(sorted(b)), tuple(sorted(a)))]
            )
            if key not in seen:
                seen.add(key)
                reactions.append(amp(a, b, particles))
        self.set_reactions(reactions, observed=(0,))


# (masses, processes): one species; a fusion into a heavier one, whose reverse is its decay
ONE = ((1.0,), [((0, 0), (0, 0, 0)), ((0, 0, 0), (0, 0))])
FUSION = ((1.0, 3.0), [((0, 0), (1,)), ((0, 1), (0, 1))])


def _particles(masses, rows, conditional=False):
    out = []
    for m in masses:
        if conditional:  # per-row states: a condition column across the rows
            p = mlp_particle(mass=m, statistics="bose")
            p.prepare(torch.linspace(-1.0, 1.0, rows).unsqueeze(-1))
        else:
            p = direct_particle(mass=m, statistics="bose")
            p.prepare(torch.zeros(rows, 0))
        out.append(p)
    return out


def _pull(a, b):
    """(mean a - mean b) over its standard error, both (n,) samples."""
    se = math.hypot(a.std().item(), b.std().item()) / math.sqrt(a.numel())
    return (a.mean() - b.mean()).item() / se


@torch.no_grad()
@pytest.mark.parametrize(
    "masses, proc",
    [
        ((1.0,), ((0, 0), (0, 0, 0))),
        ((1.0, 0.3), ((0, 1), (0, 1))),
        ((1.0, 3.0), ((0, 0), (1,))),
    ],
)
def test_reverse_density_is_the_reverse_draws_law(masses, proc):
    """qhat (the inner draws' estimate of the reverse rows' density at a row) integrates h like
    the reverse draws themselves: E_p[h qhat / p] = E_rev[h 1_valid], the acceptance for h = 1."""
    torch.manual_seed(0)
    rows = 2000
    particles = _particles(masses, rows)
    p = particles[0]
    bath = _LegsBath(particles, [proc])
    bath.set_reverse_sampling(True, True)
    term = bath.process_list[0]
    y_rev, _, valid = term.sample_reverse(rows)
    y = p.sample_outer(1)[0]
    qhat = term.reverse_weights(term.sample_inner(32, y), y).mean(-1)
    ratio = qhat / p.outer_log_prob(y).exp().reshape(-1)
    y, y_rev, valid = y.reshape(-1), y_rev.reshape(-1), valid.reshape(-1).to(y)
    for h in (torch.ones_like, lambda t: t, lambda t: t * t):
        assert abs(_pull(h(y_rev) * valid, h(y) * ratio)) < 4


def _mirror_bath(procs, masses, rows, madnis):
    """_LegsBath under reverse sampling; flows randomly perturbed."""
    particles = _particles(masses, rows)
    bath = _LegsBath(particles, procs, madnis=MADNIS_CFG if madnis else None)
    bath.set_reverse_sampling(True, True)
    if madnis:
        bath.madnis.build(torch.device("cpu"))
        _perturb(bath, 0.3)
    return bath


@torch.no_grad()
@pytest.mark.parametrize(
    "procs, masses",
    [
        ([((0, 0), (0, 0, 0))], (1.0,)),  # observed at both sides
        ([((0, 0), (1,))], (1.0, 3.0)),  # a decay mirror
        ([((0,), (1, 1))], (3.0, 1.0)),  # a fusion mirror: its windowed leg at each event's y_b
    ],
)
def test_reverse_density_at_its_own_draws_is_their_density(procs, masses):
    """reverse_log_density at sample_reverse's events equals the density the draw had: b's f law
    per dPi_b x 1/(the mirror's flow-free forward det) x y1^2/(4 pi^2 E1), also for several
    events per row, each scored at its own y_b (an inner draw's layout); the draw leaves the
    bath's flows (perturbed) and their records alone."""
    rows = 500
    bath = _mirror_bath(procs, masses, rows, madnis=True)
    flows = [term.madnis for term in bath.process_list if term.madnis is not None]
    for m in flows:
        m._draw = "untouched"
    for term in bath.process_list_by_particle[0]:
        mirror = term.mirror
        b = mirror.particles[mirror.legs[0]]
        draws = []
        for seed in (1, 2, 3):
            torch.manual_seed(seed)
            y1, p, valid = (x.unsqueeze(1) for x in term.sample_reverse(rows))
            torch.manual_seed(seed)  # the same draw again, for its det
            y_b, log_prob_b = b.sample(1)
            det = mirror.channels[0].draw(1, y_b).det
            E1 = term.particles[term.legs[0]].get_energy(y1)
            want = (
                -det.log()
                + _leg_log_density(b, y_b, log_prob_b)
                + 2 * y1.log()
                - (4 * math.pi**2 * E1).log()
            )
            draws.append((y1, p, valid & (det > 0), want))
        # three draws side by side per row, as an inner draw's events are: each at its own y_b
        y1, p, ok, want = (torch.cat(x, dim=1) for x in zip(*draws, strict=True))
        assert ok.float().mean() > 0.5
        got = term.reverse_log_density(p, y1, term._leg_values(p)[1])
        assert (got - want)[ok].abs().max() < 1e-7, (term, (got - want)[ok].abs().max())
    assert all(m._draw == "untouched" for m in flows)


def _row_integrals(bath, p, nsamples, seed, accumulate=1):
    """Per row phi * step_term / density for phi = 1, y, over draw_outer's rows, after one step
    term whose committed splits the draw takes (as a march)."""
    torch.manual_seed(seed)
    y, rows = bath.draw_outer(0)
    bath.get_collision_step_term(y.reshape(-1), nsamples, accumulate=accumulate, rows=rows)
    bath.commit_allocation()
    y, rows = bath.draw_outer(0)
    y = y.reshape(-1)
    term = bath.get_collision_step_term(y, nsamples, accumulate=accumulate, rows=rows)
    w = term.row_weight
    if w is None:
        w = 1 / p.outer_log_prob(y).exp().reshape(-1)
    w = term.step_term * w
    return [w, y * w], term


def _perturb(bath, scale):
    g = torch.Generator().manual_seed(11)
    for _, flow in bath.madnis._channel_flows():
        for t in flow.flow_fwd.global_params.values():
            t.add_(scale * torch.randn(t.shape, generator=g, dtype=t.dtype))


@torch.no_grad()
@pytest.mark.parametrize(
    "case, accumulate, conditional",
    [
        (ONE, 1, False),  # ~5 % empty rows: the 3 -> 2 reverse below threshold
        (FUSION, 2, True),  # accumulated draws, per-row states
    ],
)
def test_reverse_rows_keep_the_step_terms_row_integrals(case, accumulate, conditional):
    """With reverse_sampling, rows half from reverse events weighed by 1/rho, the first event
    in the inner draw, give the row integrals of the step term that rows from the outer law
    give; also with empty rows (an invalid attempt, weight 0)."""
    rows = 2000
    masses, procs = case
    particles = _particles(masses, rows, conditional)
    p = particles[0]
    off = _LegsBath(particles, procs)
    ref, _ = _row_integrals(off, p, 32, seed=1)
    on = _LegsBath(particles, procs)
    on.set_reverse_sampling(True, True)
    new, term = _row_integrals(on, p, 32 // accumulate, seed=2, accumulate=accumulate)
    assert 0.2 < term.reverse["reverse_share"] < 0.6
    assert term.row_weight is not None and torch.isfinite(new[0]).all()
    for a, b in zip(ref, new, strict=True):
        assert abs(_pull(a, b)) < 4


@torch.no_grad()
def test_reverse_rows_close_the_energy_balance():
    """chi chi <-> chi chi chi with a t-dependent |M|^2 conserves energy: int y^2 E C dy = 0,
    C = 3 C3 + 2 C2 (one reaction observed at both sides). At m/T 15 the 3 -> 2 products sit far
    above p's rows; there rows from p alone estimate the balance at O(1) of the loss with
    heavy tails, the reverse rows to ~2 %."""
    rows = 4000
    p = _particles((15.0,), rows)[0]
    bath = _LegsBath([p], ONE[1], amp=_TAmp)
    bath.set_reverse_sampling(True, True)
    torch.manual_seed(3)
    y, outer = bath.draw_outer(0)
    y = y.reshape(-1)
    term = bath.get_collision_step_term(y, 64, rows=outer)
    E = p.get_energy(y).reshape(-1)
    # step_term = tilt_weight(y^2, E) C/H; empty rows weigh 0
    z = term.step_term * y**2 * E / tilt_weight(y**2, E, p.g_power) * term.row_weight
    assert abs(z.mean() / (z.std() / math.sqrt(rows))) < 4
    assert abs(z.mean()) < 0.1 * z.abs().mean()


@pytest.mark.parametrize("closed", [False, True])
def test_mixture_shares_reach_the_simplex_minimum(closed):
    """The reverse shares minimise J(beta) = sum_r a_r / (base_r + t beta.q_r) over the simplex:
    no point of a 1/200 grid lies below them, also where the minimum has a zero share."""
    g = torch.Generator().manual_seed(4)
    a = torch.rand(300, generator=g, dtype=torch.float64) ** 4
    base = 0.5 * torch.rand(300, generator=g, dtype=torch.float64)
    q = torch.rand(3, 300, generator=g, dtype=torch.float64) * torch.tensor([[1.0], [3.0], [0.5]])
    if closed:
        q[2] *= 1e-6  # a reverse that rarely opens
    beta = _mixture_shares(a, base, q, 0.5)

    def J(b):
        return float((a / (base + 0.5 * (b.unsqueeze(-1) * q).sum(0))).sum())

    n = 200
    grid = min(
        J(torch.tensor([i / n, j / n, (n - i - j) / n], dtype=torch.float64))
        for i in range(n + 1)
        for j in range(n + 1 - i)
    )
    assert abs(float(beta.sum()) - 1) < 1e-12 and (beta >= 0).all()
    assert J(beta) <= grid * (1 + 1e-9)
    if closed:
        assert beta[2] < 1e-3
