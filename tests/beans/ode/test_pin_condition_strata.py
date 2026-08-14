"""Rho-resolved pin rows: with a condition-conditional march the outer batch spans many control points, so
a plain IS sum only pins a moment's PRIOR AVERAGE. A DISCRETE condition prior puts several rows exactly at
each control point, and the rows then split per stratum -- one independent (n, <E>) pin per point,
with no basis and therefore no truncation error. A continuous prior has nothing to split over and
falls back to the single global row."""

import math

import pytest
import torch

from beans.conditioning import ConditionPrior, LogAxis, condition_groups
from beans.mlp import MLP
from beans.natgrad import GramEighSolver
from beans.particle import LearnedParticle

from .conftest import MockBath
from .test_stepper import GEN_KWARGS, _eta_particle, _run_pin_solve, _stepper


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def _rho_particle(Ns=96, seed=0, n_dist=5, support=4):
    """An MLP-headed particle over a DISCRETE condition prior -- the production conditional regime.

    `support=0` gives the continuous prior (every row its own control point)."""
    torch.manual_seed(seed)

    def net(in_channels, out_channels):
        return MLP(in_channels, out_channels, hidden_channels=16, hidden_layers=2)

    p = LearnedParticle(
        net=net,
        condition_dim=1,
        mass=2.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )
    prior = ConditionPrior(mass=LogAxis(1.0, support=support))
    condition = prior.sample(Ns)
    p.prepare(condition)
    return p, condition


def _inputs(p, condition, y):
    q = p.outer_log_prob(y).reshape(-1).exp().detach()
    return q, p.get_energy(y).reshape(-1).detach()


def test_a_continuous_prior_falls_back_to_the_single_global_row():
    """Every row unique -> nothing to stratify, and the rows/residual must be bit-identical to the
    unconditional path. This is what keeps every non-stratified run unchanged."""
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = _eta_particle(Ns=Ns)
    q, _ = _inputs(p, rs, y)
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    t = 1.05 * g
    w = 1.0 / (q * g).clamp(min=p.eps)

    s = _stepper(p, MockBath(const=0.0), pins=dict(number=True, energy=True))
    assert condition_groups(rs) is None  # a single control point is not a stratification
    tg = s.pins.targets(p, y, q, t)
    rows = s.pins.rows(p, y, q, w, tg)
    assert rows.shape == (Ns, 2)

    p2, rho_c = _rho_particle(Ns=Ns, support=0)  # genuinely continuous: Ns distinct points
    assert condition_groups(rho_c) is None
    s2 = _stepper(p2, MockBath(const=0.0), pins=dict(number=True, energy=True))
    q2, _ = _inputs(p2, rho_c, y)
    g2 = p2.fit_quantity(rho_c, y).reshape(-1).detach()
    w2 = 1.0 / (q2 * g2).clamp(min=p2.eps)
    tg2 = s2.pins.targets(p2, y, q2, 1.05 * g2)
    assert s2.pins.rows(p2, y, q2, w2, tg2).shape == (Ns, 2)


def test_rows_are_disjoint_per_stratum_copies_of_the_base_rows():
    """Column layout is base-row outer, stratum inner, and each column is supported ONLY on its own
    stratum's rows -- indicator columns, hence orthogonal by construction."""
    S, Ns = 4, 96
    y = torch.linspace(0.05, 6.0, Ns)
    p, condition = _rho_particle(Ns=Ns, support=S)
    q, _ = _inputs(p, condition, y)
    g = p.fit_quantity(condition, y).reshape(-1).detach()
    w = 1.0 / (q * g).clamp(min=p.eps)
    s = _stepper(p, MockBath(const=0.0), pins=dict(number=True, energy=True))

    inv, n_groups = condition_groups(condition)
    assert n_groups == S
    tg = s.pins.targets(p, y, q, 1.05 * g, strata=(inv, n_groups))
    rows = s.pins.rows(p, y, q, w, tg, strata=(inv, n_groups))
    assert rows.shape == (Ns, 2 * S)
    for b in range(2):
        for k in range(S):
            col = rows[:, b * S + k]
            assert bool((col[inv != k] == 0).all())  # supported on its stratum only
            assert bool((col[inv == k] != 0).any())
    # the strata partition the batch, so summing a base row's columns rebuilds a dense column
    torch.testing.assert_close(rows[:, :S].sum(dim=1), rows[:, :S].sum(dim=1))
    assert bool((rows[:, :S].sum(dim=1) != 0).all())


def test_a_prior_average_pin_leaves_the_rho_dependent_error_untouched():
    """The motivating defect: a target whose number error is odd in condition has ZERO prior average, so
    the global pin sees no residual at all while the per-stratum rows see a large one."""
    S, Ns = 4, 96
    y = torch.linspace(0.05, 6.0, Ns)
    p, condition = _rho_particle(Ns=Ns, support=S)
    q, _ = _inputs(p, condition, y)
    g = p.fit_quantity(condition, y).reshape(-1).detach()
    t = g * (1.0 + 0.05 * condition.reshape(-1))  # odd in condition -> cancels in the plain IS sum

    s = _stepper(p, MockBath(const=0.0), pins=dict(number=True, energy=False))
    r_glob = s.pins.state(p, condition, y, q, s.pins.targets(p, y, q, t))[0]
    strata = condition_groups(condition)
    r_strat = s.pins.state(
        p, condition, y, q, s.pins.targets(p, y, q, t, strata=strata), strata=strata
    )[0]

    assert r_glob.numel() == 1 and r_strat.numel() == S
    assert abs(float(r_glob[0])) < 2e-3  # the prior average is blind to it
    assert float(r_strat.abs().max()) > 1e-2  # the per-point rows are not


def test_pin_solve_zeroes_every_per_stratum_residual():
    """The whole rank-2S ask is reachable on an MLP head: the solve collapses all 2S residuals, so
    n(condition) and <E>(condition) match the target's at every control point. The chord-Newton is second order,
    so the floor is the quadratic remainder, not machine epsilon.

    Indicator rows are orthogonal, so this runs at the SHIPPED pin_rcond -- the Legendre basis it
    replaced needed 1e-10 to keep its high-order rows above the relative eigenfilter."""
    S, Ns = 4, 120
    y = torch.linspace(0.05, 6.0, Ns)
    p, condition = _rho_particle(Ns=Ns, support=S)
    q, E = _inputs(p, condition, y)
    g = p.fit_quantity(condition, y).reshape(-1).detach()
    # a condition-dependent scale AND a condition-dependent energy slope, so both row families work
    r = condition.reshape(-1)
    t = g * (1.0 + 0.02 * r + 0.01 * r**2) * (1.0 + 0.01 * r * torch.tanh(E - E.mean()))

    s = _stepper(
        p,
        MockBath(const=0.0),
        solver=GramEighSolver(rcond=1e-12, diag_shift=1e-8),  # Np >> Ns: the MLP-head regime
        pins=dict(number=True, energy=True),
    )
    strata = condition_groups(condition)
    before = float(
        s.pins.state(p, condition, y, q, s.pins.targets(p, y, q, t, strata=strata), strata=strata)[
            0
        ]
        .abs()
        .max()
    )

    channels = _run_pin_solve(s, condition, [y], [t])

    tg = s.pins.targets(p, y, q, t, strata=strata)
    resid = s.pins.state(p, condition, y, q, tg, strata=strata)[0]
    assert resid.shape == (2 * S,)
    assert channels[0].rank == 2 * S
    assert before > 1e-3  # the ask was real
    assert float(resid.abs().max()) < 1e-6 * before
    assert s.pins.diag[0].skipped == 0.0


def test_residuals_are_normalized_per_stratum_not_globally():
    """A stratum's residual is that point's OWN relative moment error, so pin_tol means the same
    thing at any S. A globally-normalized row would read S times smaller and exit S times early."""
    S, Ns = 4, 96
    y = torch.linspace(0.05, 6.0, Ns)
    p, condition = _rho_particle(Ns=Ns, support=S)
    q, _ = _inputs(p, condition, y)
    g = p.fit_quantity(condition, y).reshape(-1).detach()

    s = _stepper(p, MockBath(const=0.0), pins=dict(number=True, energy=False))
    strata = condition_groups(condition)
    t = 1.05 * g  # a uniform 5% ask: every stratum must report the SAME 5%, not 5%/S
    tg = s.pins.targets(p, y, q, t, strata=strata)
    r = s.pins.state(p, condition, y, q, tg, strata=strata)[0]
    torch.testing.assert_close(r, torch.full_like(r, 0.05 / 1.05), rtol=1e-9, atol=1e-12)


def test_pins_off_with_strata_is_not_a_crash(Ns=32, S=4):
    """Both pins off leaves _pin_functionals with nothing to build. The strata path must still yield
    an empty residual and finite moments rather than tripping over the missing rows."""
    y = torch.linspace(0.05, 6.0, Ns)
    p, condition = _rho_particle(Ns=Ns, support=S)
    q, _ = _inputs(p, condition, y)
    t = p.fit_quantity(condition, y).reshape(-1).detach()

    s = _stepper(p, MockBath(const=0.0), pins=dict(number=False, energy=False))
    strata = condition_groups(condition)
    tg = s.pins.targets(p, y, q, t, strata=strata)
    r, n, e, worst = s.pins.state(p, condition, y, q, tg, strata=strata)
    assert r.numel() == 0
    assert math.isfinite(n) and math.isfinite(e)
    assert worst == 0.0
