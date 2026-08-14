"""Where the V6 pairwise attractor is (and is not) perturbative, and what that costs.

`test_neff_mixing_closure.py` checks the closure's algebra; this file checks the REGIME it runs in.
Three statements, all closed-form (no particles, no Monte Carlo):

1. |h/Delta| -- the parameter the pairwise attractor expands in -- is ~1e-5..0.23 for the two
   electron pairs but a temperature-independent ~5.7 for the mu-tau pair, because the matter
   potential is flavour-blind between mu and tau and cannot lift their splitting. That is PHYSICS,
   not a bug: it is why the closure's alarm is thresholded on a dF-weighted meter (§0.8) and why
   §v6.5's ATAO upgrade exists.
2. The oscillation source S_a therefore carries an own-f slope of 2 (h/Delta)^2 ~ 64 times the
   collision rate on that pair. Integrated explicitly it diverges below the controller's own step
   floor; folded into the Patankar rate (what `_mixing_step_term` does at osc_implicit > 0; the shipped
   default is 0, i.e. the flavour source stays OUT of the rate) it contracts at any h.
3. A PAIRWISE |F_ab| bound is not sufficient for a physical F -- hence the Gershgorin row bound in
   `psd_clamp`.

See NEFF_MIXING_PLAN.md §0.7 (findings) and §0.8 (fixes). The numbers here are locks: the regime
map and the stiffness ratio are properties of the PMNS matrix, so they survive any future fix.
"""

import math
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from experiments.neff import mixing as mx


def _dlogx_min():
    # read, not copied: the assertions below are CONDITIONAL on the controller's floor, so a retune
    # in the yaml must move them rather than quietly falsify their conclusion
    GlobalHydra.instance().clear()
    config_dir = str(Path(__file__).resolve().parents[2] / "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        return float(compose(config_name="neff_mixing").evolution.dlogx_min)


DLOGX_MIN = _dlogx_min()


@pytest.fixture(autouse=True)
def dtype64():
    torch.set_default_dtype(torch.float64)
    yield


def _vacuum_h(y, a=1.0, matter=0.0, rho_nu=None):
    """H_eff at scale factor `a` (already Hubble-free: only RATIOS are used here)."""
    c = mx.Couplings(GF=1.1664e-11)
    rho_nu = torch.zeros(3, 3) if rho_nu is None else rho_nu
    H = mx.h_eff(y, c.vacuum(a), matter, rho_nu, c.c_w(a), c.c_z(a))
    return 0.5 * (H + H.transpose(-1, -2))


def _marched_h(delta_mutau=3.0e4):
    """H_eff/H (the closure's own clock), normalised so Delta_mutau matches a marched value.

    Only the RATIO Delta/D matters for the source's stiffness, and h/Delta is scale-free, so fixing
    Delta_mutau is enough to put the state on the march's footing (see NEFF_MIXING_PLAN.md §0.7)."""
    H = _vacuum_h(torch.tensor([1.0]), matter=1e12)  # e-pairs deeply matter-dominated
    return H * (delta_mutau / float(H[0, 1, 1] - H[0, 2, 2]))


def _ratios(H, f=None):
    f = torch.zeros(*H.shape[:-1]) if f is None else f
    h, delta, _ = mx._pair_terms(H, f)
    return (h.abs() / delta.abs().clamp(min=1e-300)).reshape(-1, 3, 3)


# --- 1. the regime map ----------------------------------------------------------------------------


def test_the_mu_tau_pair_is_never_perturbative_and_no_matter_potential_can_fix_it():
    """|h/Delta|_mutau = |tan 2*theta23| / 2 -- a PMNS constant, free of y, of a, and of the matter
    potential (which is identical for mu and tau, so it cancels out of Delta_mutau exactly)."""
    y = torch.tensor([0.05, 1.0, 20.0])
    want = abs(math.tan(2.0 * math.asin(math.sqrt(mx.SIN2_TH23)))) / 2.0
    r = _ratios(_vacuum_h(y))
    assert float(r[0, 1, 2]) == pytest.approx(want, rel=0.06)  # theta13 shifts it by a few percent
    assert float(r[0, 1, 2]) > 5.0

    # constant in y and in the scale factor: both h and Delta of the vacuum term carry a^2/(2y)
    assert torch.allclose(r[:, 1, 2], r[0, 1, 2].expand(3), rtol=1e-12)
    assert float(_ratios(_vacuum_h(y, a=137.0))[0, 1, 2]) == pytest.approx(
        float(r[0, 1, 2]), rel=1e-12
    )

    # ...and a matter potential large enough to make the electron pairs deeply perturbative leaves
    # the mu-tau ratio bit-identical: Pi_e and the (degenerate) rho_nu cancel from Delta_mutau
    deep = _ratios(_vacuum_h(y, matter=1e12))
    assert float(deep[:, 0, 1].max()) < 1e-3 and float(deep[:, 0, 2].max()) < 1e-3
    assert float(deep[0, 1, 2]) == pytest.approx(float(r[0, 1, 2]), rel=1e-12)

    # consequence: a raw `max_h_over_delta > 0.3` alarm would fire on every osc_scale != 0 run,
    # from a pair whose h/Delta no run can change -- the same false-positive shape the gap/H alarm
    # had before it was gated on osc_scale (§0.6 F-R3). Hence `h_over_delta_weighted` (§0.8).
    assert float(r[0, 1, 2]) > 0.3


def test_the_electron_pairs_run_from_matter_domination_to_a_vacuum_asymptote():
    """The e-mu / e-tau ratios are tiny only while the matter term dominates. Once it drops away
    they saturate at ~0.23 / ~0.21 -- i.e. a ~20% pairwise-closure error through the whole neutrino
    decoupling window, not the ~1e-3 the matter-dominated estimate suggests."""
    y = torch.tensor([1.0])
    hot = _ratios(_vacuum_h(y, matter=1e12))  # T well above decoupling
    cold = _ratios(_vacuum_h(y, matter=0.0))  # vacuum-dominated
    assert float(hot[0, 0, 1]) < 1e-5 and float(hot[0, 0, 2]) < 1e-5
    assert float(cold[0, 0, 1]) == pytest.approx(0.228, abs=0.01)
    assert float(cold[0, 0, 2]) == pytest.approx(0.206, abs=0.01)


# --- 2. the source is stiff -----------------------------------------------------------------------


def _slope(H, f, D):
    """-dS_a/df_a of `osc_source`, in closed form."""
    h, delta, _ = mx._pair_terms(H, f)
    return 2.0 * (h * h * D / (D * D + delta * delta).clamp(min=1e-300)).sum(-1)


def test_the_source_slope_is_the_analytic_own_f_derivative():
    torch.manual_seed(0)
    a = torch.randn(5, 3, 3)
    H = 0.5 * (a + a.transpose(-1, -2))  # osc_source's algebra assumes h_ab == h_ba
    H = (
        H
        - torch.diag_embed(H.diagonal(dim1=-2, dim2=-1))
        + torch.diag_embed(1e2 * torch.tensor([1.0, -0.3, 0.7]) + torch.randn(5, 3))
    )
    D = mx.damping_matrix(torch.rand(5, mx.N_COMPONENTS) * 2.0)
    f = (torch.rand(5, 3) * 0.4 + 0.1).requires_grad_(True)
    want = _slope(H, f.detach(), D)
    for a in range(3):
        got = torch.autograd.grad(mx.osc_source(H, f, D)[:, a].sum(), f, retain_graph=True)[0]
        assert torch.allclose(-got[:, a], want[:, a], rtol=1e-10)


def test_the_source_slope_is_two_h_over_delta_squared_times_the_collision_rate():
    """With the flavours degenerate every D_ab equals the observed species' Patankar rate, so the
    source's own-f slope is exactly 2 (h/Delta)^2 * kappa. For the physical theta23 that is ~64 --
    NOT the "four orders below D_aa" the `_mixing_step_term` comment claims."""
    H = _marched_h()  # H_eff/H, with Delta_mutau at a value the march actually reports
    f = torch.tensor([[0.3, 0.3, 0.3]])
    kappa = 2.0
    D = mx.damping_matrix(torch.full((1, mx.N_COMPONENTS), kappa))
    r = float(_ratios(H)[0, 1, 2])
    assert float(_slope(H, f, D)[0, 1]) == pytest.approx(2.0 * r * r * kappa, rel=1e-6)
    assert 2.0 * r * r > 60.0
    # The mu-tau DIFFERENCE mode relaxes at 2*slope, so explicit Euler diverges once
    # slope*dlogx > 1, i.e. kappa*dlogx > 1/(2 (h/Delta)^2) ~ 0.0155. Even at the controller's hard
    # step floor that only needs kappa > 0.78 per dlnx -- the fixture bath measures 1.6-3.9 at
    # logx = -1, so the march is already inside the unstable region and cannot step its way out.
    assert 1.0 / (2.0 * r * r * DLOGX_MIN) < 1.6


def _march_the_source(H, f0, D, dlogx, steps=12, implicit=False):
    f = f0.clone()
    out = []
    for _ in range(steps):
        S = mx.osc_source(H, f, D)
        f = f + dlogx * (S / (1.0 + dlogx * _slope(H, f, D)) if implicit else S)
        out.append(float((f[:, 1] - f[:, 2]).abs().max()))
    return out


def _stiff_state():
    # kappa ~ 2 per dlnx and Delta_mutau ~ 3e4 are what the fixture bath reports at logx ~ -1
    D = mx.damping_matrix(torch.full((1, mx.N_COMPONENTS), 2.0))
    f = torch.tensor([[0.35, 0.30, 0.30 * (1.0 + 1e-6)]])  # 1 ppm mu/tau mismatch = MC noise
    return _marched_h(), f, D


def test_explicit_integration_of_the_source_diverges_at_the_step_floor():
    """S sits OUTSIDE the Patankar rate, so the mu-tau difference mode is integrated explicitly at
    ~64x the rate the solver knows about. At the controller's own dlogx floor it blows up."""
    H, f, D = _stiff_state()
    d0 = float((f[:, 1] - f[:, 2]).abs().max())
    grown = _march_the_source(H, f, D, DLOGX_MIN)
    assert grown[-1] / d0 > 1e3  # 12 steps = 0.24 in logx, a sliver of the march
    assert grown[-1] > grown[0]  # monotone blow-up, not a transient


def test_folding_the_slope_into_an_implicit_rate_is_what_stabilises_it():
    """The proposed fix (§0.7 F-S2): the slope is a genuine own-f damping, so it belongs in the
    Patankar rate. Same state, same step -- bounded."""
    H, f, D = _stiff_state()
    d0 = float((f[:, 1] - f[:, 2]).abs().max())
    for dlogx in (DLOGX_MIN, 0.075, 0.5):  # the whole configured dlogx_max range
        tamed = _march_the_source(H, f, D, dlogx, implicit=True)
        assert tamed[-1] / d0 < 1e2
        assert math.isfinite(tamed[-1])


# --- 3. what the off-diagonals actually do, and what the PSD guard does not guarantee -------------


def test_the_offdiagonals_reach_the_marched_diagonals_only_at_second_order():
    """C_aa picks the closure's F*_ab up only through K_ab * F_ba, so `kernel_offdiag` is an
    O(|F*|^2) lever on the marched state. Halving the off-diagonals quarters its effect."""
    torch.manual_seed(3)
    f1, f3 = torch.rand(4, 3) * 0.4 + 0.1, torch.rand(4, 3) * 0.4 + 0.1
    off = torch.randn(4, 3, 3)
    off = (off + off.transpose(-1, -2)) * (1.0 - torch.eye(3)) * 0.05
    w = 1.0 + torch.rand(4, 3, 3)
    w = 0.5 * (w + w.transpose(-1, -2))
    f2, f4 = torch.rand(4) * 0.5, torch.rand(4) * 0.5

    def diagonal(eps):
        R1, R3 = torch.diag_embed(f1) + eps * off, torch.diag_embed(f3) + eps * off
        zero = torch.zeros_like(R1)
        ker = mx.kernels_nu_electron(R3, zero, f2, f4, w)
        re, _ = mx.collision_re_im(*ker, R1, zero)
        return re.diagonal(dim1=-2, dim2=-1)

    base = diagonal(0.0)
    d1 = (diagonal(1.0) - base).abs().max()
    d2 = (diagonal(0.5) - base).abs().max()
    assert float(d1) > 0.0
    assert float(d1 / d2) == pytest.approx(4.0, rel=0.05)  # second order, not first


def test_the_pairwise_bound_alone_would_not_give_a_physical_state():
    """|F_ab| <= sqrt(f_a f_b) is NECESSARY, not sufficient: three pairs at their bound with the
    wrong relative signs give eig(F) = (-0.4, 0.8, 0.8) while no single PAIR violates anything, so
    a purely pairwise clamp would pass it through with frac == 0 (§0.7 F-S4). `psd_clamp` therefore
    also enforces the Gershgorin row sum, which IS sufficient -- this is the regression lock."""
    f = torch.tensor([[0.4, 0.4, 0.4]])
    R = 0.4 * torch.tensor([[[0.0, 1.0, 1.0], [1.0, 0.0, -1.0], [1.0, -1.0, 0.0]]])
    zero = torch.zeros_like(R)

    d = f.clamp(min=0.0, max=1.0)  # the pairwise bound on its own: satisfied to the last bit...
    mag = (R * R + zero * zero).sqrt()
    assert bool((mag <= (d.unsqueeze(-1) * d.unsqueeze(-2)).sqrt() * (1 + 1e-12)).all())
    assert (
        float(torch.linalg.eigvalsh(torch.diag_embed(f) + R).min()) < -0.1
    )  # ...and still unphysical

    Rc, _, frac = mx.psd_clamp(R, zero, f, with_frac=True)  # what the code actually does
    assert frac == 1.0  # every off-diagonal is rescaled, and the meter now says so
    ev = torch.linalg.eigvalsh(torch.diag_embed(f) + Rc)
    assert (
        float(ev.min()) >= -1e-12 and float(ev.max()) <= 1.0 + 1e-12
    )  # Gershgorin is exact-to-roundoff
    assert torch.allclose(Rc, Rc.transpose(-1, -2))  # a symmetric rescale, not a projection
