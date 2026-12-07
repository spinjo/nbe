"""beans/bath.py: inner-MC error, detailed balance, kappa, response and the channel draws."""

import math
from functools import partial

import pytest
import torch

from beans.bath import (
    Bath,
    CollisionTerm,
    Reaction,
)
from beans.generator import pad_like
from beans.particle import EquilibriumParticle

from ..conftest import direct_particle
from .conftest import MockBath


@pytest.mark.parametrize("strata", [[3, 2], [2, 1]])
def test_stratified_error_is_the_variance_of_the_mean(strata):
    """Over replicate draws of independent blocks with their own mean and spread, the reported
    variance of the mean (_chunk_stats, _reduce_mc_stats) averages to the empirical one; with a
    block of one draw it is the plain error, which errs high and is never 0."""
    torch.manual_seed(0)
    reps = 40000
    mus, sigmas = (0.0, 3.0, 1.0)[: len(strata)], (1.0, 0.2, 2.0)[: len(strata)]
    raw = torch.cat(
        [
            mu + sd * torch.randn(reps, n, dtype=torch.float64)
            for n, mu, sd in zip(strata, mus, sigmas, strict=True)
        ],
        dim=-1,
    )
    mean, m2, n = Bath._chunk_stats(raw, strata)
    reported = m2 / ((n - 1) * n)
    empirical = mean.var()
    exact = sum(k * sd**2 for k, sd in zip(strata, sigmas, strict=True)) / n**2
    assert reported.min() > 0
    if min(strata) < 2:
        assert reported.mean() > 1.5 * empirical
    else:
        # the empirical variance's own relative sd is sqrt(2 / reps) = 0.7 %
        assert abs(reported.mean() / exact - 1) < 0.02
        assert abs(empirical / exact - 1) < 0.04


def test_detailed_balance_at_equilibrium():
    """Exact equilibrium gives Lambda=0 for any proposal: step term ~ 0 and gain == loss."""
    torch.manual_seed(0)
    p = EquilibriumParticle(mass=1.0, statistics="fermi", temperature=1.0, dofs=1)
    bath = MockBath([p])
    p.prepare(torch.zeros(8, 0))
    y1, _ = p.sample(1)

    out = bath.get_collision_step_term(y1, 256)
    g_scale = (y1.reshape(-1) ** 2 * p.get_f(y1).reshape(-1)).abs().max()
    assert out.step_term.abs().max() < 1e-6 * g_scale

    bd, _ = bath.get_collision_breakdown(y1, 256)
    assert (bd.gain > 0).all()
    torch.testing.assert_close(bd.gain, bd.loss, rtol=1e-3, atol=0)
    assert bd.net.abs().max() < 1e-3 * bd.gain.max()


def test_kappa_affine_identity_boson():
    """step_term(g) = step_term(g0) - kappa*(g - g0) to fp at fixed inner-MC samples."""
    ns, nsamples, seed = 6, 400, 12345

    # A + B -> B + B observed on A: a shift of A changes only f1
    pA, pB = direct_particle(), direct_particle()
    bath = MockBath([pA, pB], idxs_in=(0, 1), idxs_out=(1, 1))
    condition = torch.zeros(ns, pA.condition_dim)
    for p in (pA, pB):
        p.prepare(condition)
    y1 = torch.linspace(0.3, 3.0, ns)

    # H depends on A's energy density, an off-diagonal Picard carries rather than kappa
    H_fixed = bath.get_hubble().detach().clone()
    bath.get_hubble = lambda: H_fixed

    torch.manual_seed(seed)
    live0 = bath.get_collision_step_term(y1, nsamples, ip=0)
    g0 = pA.fit_quantity(condition, y1).reshape(-1).detach()

    gp = pA.net.generator_params
    gp.data.copy_(pA.generator.mixture.shift_log_norm(gp.data, 1e-3))
    pA.prepare(condition)
    g1 = pA.fit_quantity(condition, y1).reshape(-1).detach()

    torch.manual_seed(seed)
    live1 = bath.get_collision_step_term(y1, nsamples, ip=0)

    assert (live0.kappa > 0).all()  # boson near equilibrium: loss > gain
    assert (g1 - g0).abs().max() > 0
    pred = live0.step_term - live0.kappa * (g1 - g0)
    torch.testing.assert_close(live1.step_term, pred, rtol=1e-9, atol=1e-12)


def _two_species(ns=5):
    """A learned fermion A and a (T, mu) boson B, prepared on ns rows."""
    torch.manual_seed(0)
    pA = direct_particle(mass=0.7, statistics="fermi")
    pB = EquilibriumParticle(
        mass=0.3,
        statistics="bose",
        temperature=1.0,
        learn_temperature=True,
        learn_chemical_potential=True,
    )
    with torch.no_grad():
        pB.net.generator_params[:] = torch.tensor([0.1, -0.2])
    condition = torch.zeros(ns, 0)
    for p in (pA, pB):
        p.prepare(condition)
    return pA, pB, torch.linspace(0.3, 3.0, ns)


def test_response_is_the_rates_derivative_along_the_pin_modes():
    """A + B -> B + B: the response integrand of each species' pin mode m is d(gain - loss)/d eps
    at f -> f e^(eps m) on every leg of that species (autograd jvp of statistical_factors)."""
    pA, pB, y1 = _two_species()
    bath = MockBath([pA, pB], idxs_in=(0, 1), idxs_out=(1, 1))
    proc = bath.process_list[0]
    torch.manual_seed(3)
    p_ev = proc.sample_inner(16, y1[:, None]).p
    ys, fs, blocked = proc.occupations(p_ev)
    _, gain, loss, _ = proc.statistical_factors(fs, blocked)
    resp = proc._response(ys, fs, blocked, gain, loss, [(0, pA), (1, pB)])
    for k, part in enumerate((pA, pB)):
        for m in range(2):

            def net(eps, part=part, m=m, k=k):
                def f(y):
                    f0 = part.get_f(y)
                    return f0 * (eps * part.pin_modes(y, f0)[..., m]).exp()

                _, f_legs, blocked_legs = proc.occupations(p_ev, occupancies={k: f})
                _, g, l_, _ = proc.statistical_factors(f_legs, blocked_legs)
                return g - l_

            zero = torch.zeros((), dtype=torch.float64)
            _, ref = torch.func.jvp(net, (zero,), (torch.ones_like(zero),))
            torch.testing.assert_close(resp[2 * k + m], ref, rtol=1e-10, atol=1e-14)


class _Unit(Reaction):
    def get_amplitude(self, p):
        return 1.0


def _view(idxs_in, idxs_out, parts, anchor=0):
    return CollisionTerm(_Unit(idxs_in, idxs_out, parts), parts, anchor)


def _decay(masses=(1.0, 0.2, 0.3), y=(1e-6, 0.5, 3.0), statistics=("fermi", "fermi", "bose")):
    parts = torch.nn.ModuleList(
        EquilibriumParticle(mass=m, statistics=s, temperature=1.0, mass0=1.0)
        for m, s in zip(masses, statistics, strict=True)
    )
    for p in parts:
        p.set_logx(0.0)
        p.prepare(torch.zeros(len(y), 0))
    return _view((0,), (1, 2), parts), torch.tensor(y).unsqueeze(-1)


def test_decay_kinematics_conserve_momentum_on_shell():
    term, y1 = _decay()
    draw = term.sample_inner(512, y1)
    p, det = draw.p, draw.det
    assert p.shape == (3, 512, 3, 4)
    torch.testing.assert_close(p[..., 0, :], p[..., 1, :] + p[..., 2, :], rtol=0, atol=1e-12)
    m2 = p[..., 0].square() - p[..., 1:].square().sum(-1)
    torch.testing.assert_close(
        m2, torch.tensor([1.0, 0.04, 0.09]).expand_as(m2), rtol=0, atol=1e-12
    )
    assert p[..., 0, 3].sub(y1).abs().max() < 1e-14  # the decaying leg along +z
    # int dPhi2 = k/(4 pi m1), k = lambda^(1/2)(1, 0.04, 0.09)/2
    k = math.sqrt((1 - 0.5**2) * (1 - 0.1**2)) / 2
    torch.testing.assert_close(det, torch.full_like(det, k / (4 * math.pi)), rtol=1e-13, atol=0)


def test_decay_detailed_balance_per_event():
    """Energy conservation makes Lambda vanish event by event at a common T, mu = 0."""
    term, y1 = _decay()
    out = term.collision_contribution(256, y1)
    assert out["net"].abs().max() < 1e-14 * out["loss"].abs().max()


def test_boltzmann_legs_carry_no_final_state_factor():
    """Maxwell-Boltzmann legs: Lambda_loss = f1 and Lambda_gain = f2 f3 with f = e^-E/T, no 1 +- f;
    kappa = 1."""
    term, y1 = _decay(statistics=("boltzmann",) * 3)
    p = term.sample_inner(64, y1).p
    net, gain, loss, kappa = term.statistical_factors(*term.occupations(p)[1:])
    f = torch.exp(-p[..., 0])  # T = 1, mu = 0, per leg
    torch.testing.assert_close(loss, f[..., 0], rtol=1e-14, atol=0)
    torch.testing.assert_close(gain, f[..., 1] * f[..., 2], rtol=1e-14, atol=0)
    torch.testing.assert_close(kappa, torch.ones_like(kappa), rtol=0, atol=0)


def _inverse_decay(masses=(0.2, 0.3, 1.0), y=(1e-6, 0.5, 3.0)):
    parts = torch.nn.ModuleList(
        EquilibriumParticle(mass=m, statistics="bose", temperature=1.0, mass0=1.0) for m in masses
    )
    for p in parts:
        p.set_logx(0.0)
        p.prepare(torch.zeros(len(y), 0))
    return _view((0, 1), (2,), parts), torch.tensor(y).unsqueeze(-1)


def test_inverse_decay_gain_is_the_e2_integral():
    """<det f3 (1+f1)(1+f2)> = int_{E-}^{E+} dE2/(8 pi p1) f3 (1+f1)(1+f2), E+- the partner energies
    of a decay m3 -> m1 m2 that leaves leg 1 at p1: (a E1 +- p1 lambda^(1/2)/2)/m1^2."""
    torch.manual_seed(1)
    masses, y = (0.2, 0.3, 1.0), (0.02, 0.5, 3.0)
    term, y1 = _inverse_decay(masses, y)
    gain = term.collision_contribution(40000, y1)["gain"].mean(dim=-1)
    m1, m2, m3 = masses
    a = (m3**2 - m1**2 - m2**2) / 2
    lam_half = math.sqrt(a**2 - m1**2 * m2**2)
    for k, p1 in enumerate(y):
        E1 = math.hypot(p1, m1)
        lo, hi = ((a * E1 + s * p1 * lam_half) / m1**2 for s in (-1, 1))
        e2 = torch.linspace(lo, hi, 200001, dtype=torch.float64)
        bose = lambda e: 1 / torch.expm1(e)  # noqa: E731
        integrand = bose(E1 + e2) * (1 + bose(torch.tensor(E1))) * (1 + bose(e2))
        want = float(torch.trapezoid(integrand, e2)) / (8 * math.pi * p1)
        assert float(gain[k]) == pytest.approx(want, rel=2.5e-2)


class _BreitWigner(Reaction):
    """chi chi -> f f through |M|^2 = 1 / ((s - M^2)^2 + M^2 G^2), at logx 0."""

    def __init__(self, particles, pole):
        super().__init__((0, 0), (1, 1), particles)
        self.pole = pole

    def get_amplitude(self, p):
        P = p[..., 0, :] + p[..., 1, :]
        s = P[..., 0].square() - P[..., 1:].square().sum(-1)
        m, w = self.pole
        return 1 / ((s - m * m).square() + (m * w) ** 2)


def _s_channel_term(pole, mapped, y=(0.02, 0.5, 2.0)):
    parts = torch.nn.ModuleList(
        EquilibriumParticle(mass=m, statistics="fermi", temperature=1.0, mass0=1.0)
        for m in (1.0, 0.3)
    )
    for p in parts:
        p.set_logx(0.0)
        p.prepare(torch.zeros(len(y), 0))
    reaction = _BreitWigner(parts, pole)
    if mapped:
        m, w = pole
        reaction.set_s_channel(lambda: m * m, w / m)
    return CollisionTerm(reaction, parts), torch.tensor(y).unsqueeze(-1)


def test_s_channel_map_is_the_uniform_draws_integral():
    """The mapped draw's mean loss per row equals the uniform draw's within 4 combined standard
    errors (width 0.05, so the uniform draw converges too)."""
    torch.manual_seed(1)
    est = []
    for mapped, n in ((True, 5000), (False, 100000)):
        term, y1 = _s_channel_term((2.2, 0.05), mapped)
        loss = term.collision_contribution(n, y1)["loss"]
        est.append((loss.mean(-1), loss.std(-1) / math.sqrt(n)))
    (a, da), (b, db) = est
    assert ((a - b).abs() < 4 * (da.square() + db.square()).sqrt()).all(), (a / b, da / a, db / b)


def _like_term(n_in, n_out, mass=0.5, seed=0):
    torch.manual_seed(seed)
    p = direct_particle(mass=mass, n_dist=5)
    p.prepare(torch.zeros(3, p.condition_dim))
    term = _view((0,) * n_in, (0,) * n_out, [p])
    return term, torch.tensor([0.3, 2.0, 8.0]).unsqueeze(-1)


def channel_log_density(term, channel, p, y1):
    """The forward (channel 0) or backward (1) channel's flow-free log density per dmu at p."""
    return term.channels[channel].log_density(p, y1, term._leg_values(p)[1])[0]


def _channels(term):
    """(draw, log density) of the forward and the backward channel."""

    def draw(c):
        return lambda n, y1: (lambda d: (d.p, d.det))(term.channels[c].draw(n, y1))

    return [(draw(c), partial(channel_log_density, term, c)) for c in (0, 1)]


@pytest.mark.parametrize(
    "make",
    [
        lambda: _like_term(2, 3),
        lambda: _like_term(3, 2),
        _inverse_decay,
        _decay,
        lambda: _s_channel_term((2.2, 0.05), mapped=True),
    ],
    ids=["2to3", "3to2", "inverse_decay", "decay", "s_channel"],
)
def test_channel_draws_conserve_momentum_and_match_their_density(make):
    """Each channel's draws are on shell and conserve momentum, its log density at them is -log
    det, and the other channel reaches them too."""
    term, y1 = make()
    n_in, legs = len(term.idxs_in), term.idxs_in + term.idxs_out
    masses = torch.stack([pad_like(term.particles[i].mass, y1) for i in legs], -1)
    channels = _channels(term)
    for draw, log_density in channels:
        torch.manual_seed(2)
        p, det = draw(400, y1)
        ok = det > 0
        assert ok.float().mean() > 0.05
        cons = p[..., :n_in, :].sum(-2) - p[..., n_in:, :].sum(-2)
        assert cons[ok].abs().max() < 1e-11
        m2 = p[..., 0].square() - p[..., 1:].square().sum(-1)
        off_shell = (m2 - masses.square().expand_as(m2))[ok.unsqueeze(-1).expand_as(m2)]
        assert off_shell.abs().max() < 1e-10
        torch.testing.assert_close(log_density(p, y1)[ok], -det.log()[ok], rtol=0, atol=1e-8)
        other = [d for _, d in channels if d is not log_density][0]
        assert torch.isfinite(other(p, y1)[ok]).all()


def test_two_channel_agrees_with_the_forward_channel():
    """Off equilibrium: gain and loss of the two-channel draw match the forward channel's."""
    term, y1 = _like_term(2, 3, seed=3)
    torch.manual_seed(4)
    ref = term.collision_contribution(40000, y1)
    term.backward_channel = True
    new = term.collision_contribution(40000, y1)
    sizes = term.strata(40000)
    for key in ("gain", "loss"):
        a, b = ref[key], new[key]
        se_a = a.std(-1) / math.sqrt(a.shape[-1])
        se_b = (sum(v.var(-1) * v.shape[-1] for v in b.split(sizes, -1)) / 40000**2).sqrt()
        pull = (a.mean(-1) - b.mean(-1)) / se_a.hypot(se_b)
        assert pull.abs().max() < 4, (key, pull)
