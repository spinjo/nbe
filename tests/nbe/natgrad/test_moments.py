"""The pins' moment target: the joint moment step and the moment residual's rows."""

import copy
from types import SimpleNamespace

import pytest
import torch

from nbe.bath import MomentSource
from nbe.natgrad.moments import (
    live_moments,
    moment_block,
    moment_step,
    moment_targets,
    source_block,
)

from ...conftest import direct_particle


@pytest.mark.parametrize("own", [2.0, -1.5])  # species 0 decays, or grows by itself (c K < 1)
def test_moment_step_is_the_exact_implicit_step_of_linear_conversion(own):
    """Two species converting at rates K (dn/dlogx = -K n): one move lands implicit Euler's
    n' = (1 + c K)^-1 n_hist from any state n_k, in relative units of n_k."""
    K = torch.tensor([[own, -0.5], [-1.5, 0.8]], dtype=torch.float64)
    n_hist = torch.tensor([1.0, 0.3], dtype=torch.float64)
    n_k = torch.tensor([0.9, 0.35], dtype=torch.float64)
    c = 0.3
    R = (n_k - n_hist + c * (K @ n_k)) / n_k
    Q = -K * n_k[None, :] / n_k[:, None]  # d(C_j / n_j) / d(dn_l / n_l)
    eye = torch.eye(2, dtype=torch.float64)
    move = moment_step(R, eye, Q, c)
    exact = torch.linalg.solve(eye + c * K, n_hist)
    torch.testing.assert_close(move, exact / n_k - 1, rtol=0, atol=1e-14)


def _live(s, changes):
    """The step term s, all of it changing; changes (number, energy), the set "ne" changes where
    either does; no conserving process left out."""
    parts = SimpleNamespace(
        changing=s.reshape(-1, 1).repeat(1, 3),
        response=torch.zeros(s.numel(), 3, 1, 2),
        changes=(*changes, any(changes)),
        dropped=(False, False, False),
    )
    return SimpleNamespace(step_term=s, stiffness=None, moments=parts)


@pytest.mark.parametrize("changes", [(True, False), (False, False)])
def test_the_block_residual_is_the_step_equation_per_part(changes):
    """A second state as the history and a third as the step term: a part whose moment set a
    process changes estimates m - m_hist - coef m_s on the rows, one no process changes is the
    exact closed form m - m_hist, in units of the number and the kinetic energy (the centred
    energy's number part on the set "ne")."""
    batchsize, coef, mass = 2048, 0.4, 2.0
    torch.manual_seed(0)
    p = direct_particle(mass=mass, statistics="fermi", n_dist=5)
    condition = torch.zeros(batchsize, 0)
    hist, step = copy.deepcopy(p), copy.deepcopy(p)
    with torch.no_grad():
        for q, amp in ((hist, 0.2), (step, 0.1)):
            for t in q.parameters():
                t.add_(amp * torch.randn_like(t))
    for q in (p, hist, step):
        q.prepare(condition)
    y = p.sample_skewed(1)[0].reshape(-1).detach()
    density = p.skewed_log_prob(y).reshape(-1).exp().detach()
    g, h, s = (q.fit_quantity(condition, y).reshape(-1).detach() for q in (p, hist, step))
    (n, e), (n_h, e_h), (n_s, e_s) = (live_moments(q, condition) for q in (p, hist, step))
    block = moment_block(0, p, ("n", "ec"), condition, y, g / density, h, 1 / density,
                         _live(s, changes), coef, n, e, (n_h, e_h))  # fmt: skip
    n, e, n_h, e_h, n_s, e_s = (float(v[0]) for v in (n, e, n_h, e_h, n_s, e_s))
    dn = n - n_h - (coef * n_s if changes[0] else 0.0)
    dn_ne = n - n_h - (coef * n_s if any(changes) else 0.0)
    de = e - e_h - (coef * e_s if changes[1] else 0.0)
    exact = torch.tensor([dn / n, (de - e / n * dn_ne) / (e - mass * n)])
    got, err = block.residual.mean(-1), block.residual.std(-1) / batchsize**0.5
    assert ((got - exact).abs() <= 4 * err + 1e-12).all()
    if not any(changes):  # closed form on every row
        torch.testing.assert_close(got, exact, rtol=1e-12, atol=0)


class _Fit:
    """A fit that is its own moment, a stand-in for the unknown that keys its responses."""


def _exchange_blocks(g, h, step_term, stiffness, coef):
    """Source blocks of two fits A, B, each reading the other through its MomentSource response;
    step_term(other) is the step term's dependence on the other fit."""
    A, B = _Fit(), _Fit()
    g, h = dict(zip((A, B), g, strict=True)), dict(zip((A, B), h, strict=True))
    blocks = []
    for me, other in ((A, B), (B, A)):
        ones = torch.ones_like(g[me])
        live = SimpleNamespace(
            step_term=step_term(g[other]) - (0.0 if stiffness is None else stiffness * g[me]),
            stiffness=None if stiffness is None else stiffness * ones,
            moments=MomentSource({other: step_term(g[other]).unsqueeze(-1)}),
        )
        blocks.append(source_block(None, me, ones, g[me], h[me] * ones, live, coef, shared=True))
    targets, failed = moment_targets(blocks, coef)
    if failed:
        return None, failed
    return [g[u][0] * (1 + t.move[0]) for u, t in zip((A, B), targets, strict=True)], None


def test_source_blocks_land_on_the_implicit_step_of_a_stiff_exchange():
    """Two fits that are their own moments relax into each other at k, s_A = k (g_B - g_A) = -s_B,
    each its own stiffness and the other's as its MomentSource response: one joint move
    lands implicit Euler's solution from any state (coef k = 2), the total at the history's,
    rows alike."""
    k, coef, h = 4.0, 0.5, (1.0, 0.8)
    g = [torch.full((5,), v, dtype=torch.float64) for v in (1.3, 0.6)]
    moved, failed = _exchange_blocks(g, h, lambda g_other: k * g_other, k, coef)
    assert failed is None
    J = torch.tensor([[1 + coef * k, -coef * k], [-coef * k, 1 + coef * k]], dtype=torch.float64)
    exact = torch.linalg.solve(J, torch.tensor(h, dtype=torch.float64))
    torch.testing.assert_close(torch.stack(moved), exact, rtol=1e-14, atol=0)
    assert float(sum(moved)) == pytest.approx(sum(h), rel=1e-14)


@pytest.mark.parametrize("cq, failed", [(0.5, None), (2.0, "unstable")])
def test_a_coupled_growth_past_its_pole_is_unstable(cq, failed):
    """Two fits destroying each other, s_A = -q g_B, s_B = -q g_A: their difference grows at q,
    so past coef q = 1 implicit Euler flips its sign. Every diagonal of S - coef Q is 1 and the
    targets stay positive (1 - 2(0.8), 0.8 - 2(1) over 1 - 4), so only the eigenvalue 1 - coef q
    tells."""
    h = (1.0, 0.8)
    g = [torch.tensor([v], dtype=torch.float64) for v in h]
    moved, got = _exchange_blocks(g, h, lambda g_other: -cq * g_other, None, 1.0)
    assert got == failed
    if failed is None:
        J = torch.tensor([[1, cq], [cq, 1]], dtype=torch.float64)
        exact = torch.linalg.solve(J, torch.tensor(h, dtype=torch.float64))
        torch.testing.assert_close(torch.stack(moved), exact, rtol=1e-14, atol=0)
