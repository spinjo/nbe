"""collision.backward_test_momenta: backward-row densities and the row integrals."""

import math

import pytest
import torch

from nbe.bath import (
    Bath,
    CollisionTerm,
    ConstantAmplitude,
    EventDraw,
    Reaction,
    _leg_log_density,
)
from nbe.particle import EquilibriumParticle

from ..conftest import direct_particle, mlp_particle
from .conftest import MADNIS_CFG, perturb_flows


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
def test_backward_density_is_the_backward_draws_law(masses, proc):
    """qhat, the event draws' estimate of the backward rows' density, gives E_p[h qhat / p] =
    E_rev[h 1_valid]."""
    torch.manual_seed(0)
    rows = 2000
    particles = _particles(masses, rows)
    p = particles[0]
    bath = _LegsBath(particles, [proc])
    bath.set_backward(True, True)
    term = bath.process_list[0]
    y_rev, _, valid = term.sample_backward(rows)
    y = p.sample_skewed(1)[0]
    qhat = term.backward_weights(term.sample_events(32, y), y).mean(-1)
    ratio = qhat / p.skewed_log_prob(y).exp().reshape(-1)
    y, y_rev, valid = y.reshape(-1), y_rev.reshape(-1), valid.reshape(-1).to(y)
    for h in (torch.ones_like, lambda t: t, lambda t: t * t):
        assert abs(_pull(h(y_rev) * valid, h(y) * ratio)) < 4


def test_decay_parent_view_is_forward_only():
    """A decay seen from its parent: one channel, no two-channel draw and no backward rows."""
    bath = _LegsBath(_particles((3.0, 1.0), 8), [((0,), (1, 1))])
    bath.set_backward(True, True)
    term = bath.process_list[0]
    assert len(term.channels) == 1 and not term.backward_channel and term.mirror is None
    assert term.strata(10) == [10, 0]


def _mirror_bath(procs, masses, rows, madnis):
    """_LegsBath under backward sampling; flows randomly perturbed."""
    particles = _particles(masses, rows)
    bath = _LegsBath(particles, procs, madnis=MADNIS_CFG if madnis else None)
    bath.set_backward(True, True)
    if madnis:
        bath.madnis.build(torch.device("cpu"))
        perturb_flows(bath, 0.3)
    return bath


@torch.no_grad()
@pytest.mark.parametrize(
    "procs, masses",
    [
        ([((0, 0), (0, 0, 0))], (1.0,)),  # observed at both sides
        ([((0, 0), (1,))], (1.0, 3.0)),  # a decay mirror
    ],
)
def test_backward_density_at_its_own_draws_is_their_density(procs, masses):
    """backward_log_density at sample_backward's events is b's law / (mirror det) x
    y1^2/(4 pi^2 E1), also with several events per row; the draw leaves the perturbed
    flows' records alone."""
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
            y1, p, valid = (x.unsqueeze(1) for x in term.sample_backward(rows))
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
        # three draws side by side per row, as an event draw's are: each at its own y_b
        y1, p, ok, want = (torch.cat(x, dim=1) for x in zip(*draws, strict=True))
        assert ok.float().mean() > 0.5
        got = term.backward_log_density(p, y1, term._leg_values(p)[1])
        assert (got - want)[ok].abs().max() < 1e-7, (term, (got - want)[ok].abs().max())
    assert all(m._draw == "untouched" for m in flows)


def _row_integrals(bath, p, nsamples, seed, accumulate=1):
    """Per row phi * step_term / density for phi = 1, y, over the test momenta drawn, after one step
    term whose committed splits the draw takes (as a march)."""
    torch.manual_seed(seed)
    y, rows = bath.draw_test_momenta(0)
    bath.get_collision_step_term(y.reshape(-1), nsamples, accumulate=accumulate, rows=rows)
    bath.commit_allocation()
    y, rows = bath.draw_test_momenta(0)
    y = y.reshape(-1)
    term = bath.get_collision_step_term(y, nsamples, accumulate=accumulate, rows=rows)
    w = term.row_weight
    if w is None:
        w = 1 / p.skewed_log_prob(y).exp().reshape(-1)
    w = term.step_term * w
    return [w, y * w], term


@torch.no_grad()
@pytest.mark.parametrize(
    "case, accumulate, conditional",
    [
        (ONE, 1, False),  # ~5 % empty rows: the 3 -> 2 reverse below threshold
        (FUSION, 2, True),  # accumulated draws, per-row states
    ],
)
def test_backward_rows_keep_the_step_terms_row_integrals(case, accumulate, conditional):
    """Rows partly from backward events give the step term's row integrals of rows from p, also
    with empty rows (an invalid attempt, weight 0)."""
    rows = 2000
    masses, procs = case
    particles = _particles(masses, rows, conditional)
    p = particles[0]
    off = _LegsBath(particles, procs)
    ref, _ = _row_integrals(off, p, 32, seed=1)
    on = _LegsBath(particles, procs)
    on.set_backward(True, True)
    new, term = _row_integrals(on, p, 32 // accumulate, seed=2, accumulate=accumulate)
    assert 0.2 < term.backward["backward_share"] < 0.6
    assert term.row_weight is not None and torch.isfinite(new[0]).all()
    for a, b in zip(ref, new, strict=True):
        assert abs(_pull(a, b)) < 4


@torch.no_grad()
def test_backward_rows_close_the_energy_balance():
    """chi chi <-> chi chi chi conserves energy, int y^2 E (3 C3 + 2 C2) dy = 0; at m/T 15 the
    3 -> 2 products sit far above p's rows, which only the backward rows reach."""
    rows = 4000
    p = _particles((15.0,), rows)[0]
    bath = _LegsBath([p], ONE[1], amp=_TAmp)
    bath.set_backward(True, True)
    torch.manual_seed(3)
    y, drawn = bath.draw_test_momenta(0)
    y = y.reshape(-1)
    term = bath.get_collision_step_term(y, 64, rows=drawn)
    E = p.get_energy(y).reshape(-1)
    # step_term = y^2 C/H; empty rows weigh 0
    z = term.step_term * E * term.row_weight
    assert abs(z.mean() / (z.std() / math.sqrt(rows))) < 4
    assert abs(z.mean()) < 0.1 * z.abs().mean()


@torch.no_grad()
def test_backward_shares_follow_the_amplitude():
    """Two copies of one reaction at |M|^2 1 and 3: the backward rows split 1 : 3 (under the first,
    uniform sample split every view's rate is linear in |M|^2, its noise included)."""
    torch.manual_seed(0)
    particles = _particles((1.0,), 2000)
    bath = Bath(particles, mP=1e3, mass0=1.0)
    low, high = (ConstantAmplitude(*ONE[1][0], particles, a) for a in (1.0, 3.0))
    bath.set_reactions([low, high], observed=(0,))
    bath.set_backward(True, True)
    y, rows = bath.draw_test_momenta(0)
    bath.get_collision_step_term(y.reshape(-1), 32, rows=rows)
    bath.commit_allocation()
    alpha = bath._backward_alpha[0]
    assert len(rows.procs) == 4
    share = sum(b for b, ch in zip(alpha, rows.procs, strict=True) if ch.reaction is low)
    assert abs(share - 0.25) < 0.03, alpha


class _ClosedForm(CollisionTerm):
    """A view with C/H = f(y) in closed form; with a law, its backward rows are y ~ Gamma(3, scale)
    at their exact density."""

    def __init__(self, bath, f, scale=1.0, law=True):
        # a decay seen from its parent is the view without a backward channel
        legs = ((0, 0), (0, 0)) if law else ((0,), (0, 0))
        super().__init__(Reaction(*legs, bath.particles), bath.particles)
        self.bath, self.f = bath, f
        self.law = torch.distributions.Gamma(*torch.tensor([3.0, 1.0 / scale]).double())

    def sample_events(self, nsamples, y1, first=None):
        failed = torch.zeros(len(y1), dtype=torch.bool)
        return EventDraw(p=None, det=y1.new_ones(len(y1), nsamples), failed=failed)

    def integrands(self, y1, draw, occupancies=None, pinned=None):
        hubble = self.bath.get_hubble().reshape(-1, 1)
        c = self.f(y1) * 2 * self.particles[0].get_energy(y1) * hubble
        return {"net": c * draw.det, "stiffness": 0 * draw.det}

    def sample_backward(self, n):
        return self.law.sample((n,)), None, torch.ones(n, dtype=torch.bool)

    def backward_weights(self, draw, y1):
        return self.law.log_prob(y1).exp() * draw.det


@torch.no_grad()
@pytest.mark.parametrize("start, tol", [(None, 0.02), ([1.0, 0.0, 0.0], 0.04)])
def test_backward_shares_are_the_rates_the_channels_rows_carry(start, tol):
    """alpha_k = Gamma_k / sum_j Gamma_j, Gamma_k = int dy y^2 |C_k / H| u_k with
    u_k = q_k / (p + q_k), by quadrature, for closed-form channels: one changing sign, one wide,
    one a loss; a view without a backward channel takes no rows; a share at 0 comes back at the
    next commit."""
    torch.manual_seed(5)
    p = _particles((1.0,), 4000)[0]
    fs = [
        lambda y: (y - 3) * torch.exp(-y),
        lambda y: 0.25 * torch.exp(-y / 2),
        lambda y: -torch.exp(-y),
    ]
    scales = [1.0, 2.0, 0.5]
    bath = Bath([p], mP=1e3, mass0=1.0)
    bath.add_term(0, _ClosedForm(bath, lambda y: 5 * torch.exp(-y), law=False))
    for f, scale in zip(fs, scales, strict=True):
        bath.add_term(0, _ClosedForm(bath, f, scale=scale))
    bath.set_backward(True, True)
    if start is not None:
        bath._backward_alpha[0] = start
    y, rows = bath.draw_test_momenta(0)
    bath.get_collision_step_term(y.reshape(-1), 32, rows=rows)
    bath.commit_allocation()

    yq = torch.linspace(1e-6, 80.0, 400000, dtype=torch.float64)
    y2 = yq**2
    p_skewed = p.skewed_log_prob(yq.reshape(4000, -1)).reshape(-1).exp()  # (rows, .) at one state
    qs = [torch.distributions.Gamma(3.0, 1.0 / scale).log_prob(yq).exp() for scale in scales]
    gamma = torch.stack(
        [
            torch.trapezoid(y2 * f(yq).abs() * q / (p_skewed + q), yq)
            for f, q in zip(fs, qs, strict=True)
        ]
    )
    want = gamma / gamma.sum()
    assert (torch.tensor(bath._backward_alpha[0]) - want).abs().max() < tol, (
        bath._backward_alpha[0],
        want,
    )


@torch.no_grad()
def test_a_backward_channel_at_share_zero_keeps_one_row():
    """A production where neither p nor the other channel lands is read by its own row alone:
    from share 0 it holds one row and is back at Gamma_k / sum_j Gamma_j after one commit."""
    torch.manual_seed(3)
    rows_n = 4000
    p = _particles((1.0,), rows_n)[0]

    def y2(y):
        return y**2

    def far_law(y):
        return torch.distributions.Gamma(3.0, 1.0 / 40.0).log_prob(y).exp()

    fs = [lambda y: torch.exp(-y), lambda y: 0.5 * far_law(y) / y2(y)]
    scales = [1.0, 40.0]
    bath = Bath([p], mP=1e3, mass0=1.0)
    for f, scale in zip(fs, scales, strict=True):
        bath.add_term(0, _ClosedForm(bath, f, scale=scale))
    bath.set_backward(True, True)
    bath._backward_alpha[0] = [1.0, 0.0]
    y, rows = bath.draw_test_momenta(0)
    assert rows.shares == [(rows_n // 2) / rows_n, 1 / rows_n], rows.shares
    assert (rows.proc == 1).sum() == 1
    bath.get_collision_step_term(y.reshape(-1), 32, rows=rows)
    bath.commit_allocation()

    yq = torch.linspace(1e-6, 1200.0, 400000, dtype=torch.float64)
    p_skewed = p.skewed_log_prob(yq.reshape(rows_n, -1)).reshape(-1).exp()
    qs = [torch.distributions.Gamma(3.0, 1.0 / scale).log_prob(yq).exp() for scale in scales]
    gamma = torch.stack(
        [
            torch.trapezoid(y2(yq) * f(yq).abs() * q / (p_skewed + q).clamp(min=1e-300), yq)
            for f, q in zip(fs, qs, strict=True)
        ]
    )
    want = gamma / gamma.sum()
    assert want[1] > 0.3, want  # the far channel's rate is a large part
    assert (torch.tensor(bath._backward_alpha[0]) - want).abs().max() < 0.03, (
        bath._backward_alpha[0],
        want,
    )


@torch.no_grad()
@pytest.mark.parametrize("backward", [False, True])
def test_number_balance_between_species_with_dofs(backward):
    """0 0 <-> 1 1 with dofs 3 and 2: what species 0 loses, species 1 gains, g0 int y^2 C0 +
    g1 int y^2 C1 = 0; a wrong 1/g1 or multiplicity breaks it."""
    torch.manual_seed(0)
    rows, chunks = 300, 10
    particles = [
        EquilibriumParticle(mass=m, statistics="bose", temperature=T, dofs=g)
        for m, T, g in ((1.0, 1.0, 3), (0.5, 1.3, 2))
    ]
    for p in particles:
        p.prepare(torch.zeros(rows, 0))
    bath = Bath(particles, mP=1e3, mass0=1.0)
    bath.set_reactions([_TAmp((0, 0), (1, 1), particles)], observed=(0, 1))
    bath.set_backward(backward, backward)
    totals = []
    for _ in range(chunks):
        total = 0.0
        for ip, p in enumerate(particles):
            y, log_q = p.sample(1)
            net = bath.get_collision_breakdown(y.reshape(-1), 64, ip=ip)[0].net
            w = y.reshape(-1) ** 2 / log_q.exp().reshape(-1)
            total = total + p.dofs * (w * net).mean()
            scale = p.dofs * (w * net.abs()).mean()
        totals.append(total / scale)
    totals = torch.stack(totals)
    se = totals.std() / math.sqrt(chunks)
    assert se < 0.03 and abs(totals.mean()) < 4 * se
