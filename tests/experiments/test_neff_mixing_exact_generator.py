"""The exact quasi-static flavour generator `mx.exact_generator` (NEFF_MIXING_PLAN.md V8/§0.11).

`osc_source`/`osc_slope` reduce the quasi-static balance one PAIR at a time. `exact_generator`
reduces the whole 9-component system at once (Schur complement of the off-diagonal block), so it
carries the coupling between different pairs' coherences that the pairwise form drops. These tests
pin four things:

1. the STRUCTURE that makes it usable as a Patankar rate -- symmetric, rows and columns sum to zero
   (trace conserved, equal occupancies a fixed point), spectrum <= 0, `-W_aa >= 0`;
2. that the pairwise closure IS its |h/Delta| << 1 limit, so the two agree where v6 was valid;
3. the PHYSICS numbers at the decoupling peak, where they disagree by design;
4. the two-state (nu_e, nu_x) reduction the march needs: `R_ex = -W_ee` is positive and NOT stiff
   (`R_ex/D <= 1.43`), against the pairwise mu-tau slope's ~64*D -- the amplifier that drove
   scan20's energy leak.

Closed-form throughout: no particles, no Monte Carlo. The physical setup mirrors
`AdiabaticClosure.h_eff_over_hubble` at scale factor a = 1 (comoving == physical there).
"""

import math

import pytest
import torch

from experiments.neff import mixing as mx

GF = 1.1663787e-11  # MeV^-2
M_PL = 1.22091e22  # MeV
ZETA = math.pi**2 / 30.0
ME = 0.51099895


@pytest.fixture(autouse=True)
def dtype64():
    torch.set_default_dtype(torch.float64)
    yield


def _physical(T, y):
    """(H_eff/H, D_ab) at photon temperature T [MeV] and y = p/T, both per dlnx.

    Relativistic equilibrium bath (m_e -> 0: photons + e+- + 3 nu), and the nu-nu damping
    coefficient from `mx.bennett_dfit` -- Bennett et al. eq. (3.2)/(B.10), the literature closed
    form the kernels were already benchmarked against (§0.4).
    """
    rho_g, rho_e, rho_nu1 = 2 * ZETA * T**4, 3.5 * ZETA * T**4, 1.75 * ZETA * T**4
    hub = math.sqrt(8 * math.pi * (rho_g + rho_e + 3 * rho_nu1) / 3.0) / M_PL
    c = mx.Couplings(GF)
    p = torch.as_tensor(float(y) * T)
    H = mx.h_eff(
        p, c.vacuum(1.0), (4.0 / 3.0) * rho_e, torch.eye(3) * rho_nu1, c.c_w(1.0), c.c_z(1.0)
    )
    H = 0.5 * (H + H.transpose(-1, -2)) / hub
    D = float(
        2 * GF**2 * p * T**4 * mx.bennett_dfit(torch.as_tensor(float(y))) / (2 * math.pi) ** 3
    )
    return H, (D / hub) * (1.0 - torch.eye(3))


def _grid():
    for T in (20.0, 10.0, 5.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.2):
        for y in (0.3, 1.0, 3.15, 8.0, 15.0, 25.0):
            yield T, y


# --- 1. structure ---------------------------------------------------------------------------------


def test_the_exact_generator_is_a_symmetric_trace_conserving_relaxation():
    """Rows AND columns sum to zero: equal occupancies are a fixed point (rows) and the flavour
    trace is conserved exactly (columns). The spectrum is <= 0 and -W_aa >= 0, which is what makes
    it a legal Patankar rate."""
    for T, y in _grid():
        Hh, D = _physical(T, y)
        W = mx.exact_generator(Hh, D)
        scale = float(W.abs().max())
        assert float((W - W.transpose(-1, -2)).abs().max()) <= 1e-12 * scale
        assert float(W.sum(dim=-1).abs().max()) <= 1e-12 * scale, f"row sum at T={T}, y={y}"
        assert float(W.sum(dim=-2).abs().max()) <= 1e-12 * scale, f"col sum at T={T}, y={y}"
        assert float(torch.linalg.eigvalsh(W).max()) <= 1e-12 * scale
        assert float(W.diagonal(dim1=-2, dim2=-1).max()) <= 0.0


def test_the_generator_broadcasts_over_a_batch_of_nodes():
    """The march calls this on the (Ns,) outer draw; batched must equal node-by-node."""
    nodes = [_physical(3.0, y) for y in (0.5, 3.15, 12.0)]
    Hb = torch.stack([h for h, _ in nodes])
    Db = torch.stack([d for _, d in nodes])
    W = mx.exact_generator(Hb, Db)
    assert W.shape == (3, 3, 3)
    for i, (h, d) in enumerate(nodes):
        assert torch.allclose(W[i], mx.exact_generator(h, d), rtol=1e-10, atol=0.0)


def test_the_solve_stays_conditioned_over_the_whole_march():
    """H_eff/H spans ~10 decades between x0 and freeze-out, but E's CONDITION number is set by
    PMNS ratios, not by that scale -- measured ~56 throughout. The row-sum residual is the meter."""
    for T in (20.0, 5.0, 1.0, 0.2, 0.05, 0.01):
        Hh, D = _physical(T, 3.15)
        W = mx.exact_generator(Hh, D)
        assert float(W.sum(dim=-1).abs().max()) <= 1e-12 * float(W.abs().max()), f"T={T}"


# --- 2. the pairwise closure is its perturbative limit ---------------------------------------------


def test_the_pairwise_closure_is_the_first_order_limit_of_the_exact_generator():
    """Scaling H_eff's off-diagonals by eps drives every |h/Delta| -> 0, where the pair-by-pair
    reduction becomes exact -- so v6 IS V8's perturbative limit, and the two compute the same
    physics. The convergence is FIRST order in eps: the leading correction to W_ab is the
    three-flavour path h_ac h_cb, one power of the mixing strength above the pairwise h_ab^2. With
    a measured coefficient ~8.6, extrapolating to the real H (eps = 1) predicts an O(8) miss --
    which is the factor 7.5 §0.11 measures directly. Nothing here is fitted to that."""
    f = torch.full((3,), 0.5)
    off = (1.0 - torch.eye(3)).bool()
    errs = {}
    for eps in (1e-2, 1e-3, 1e-4):
        Hh, D = _physical(3.0, 3.15)
        diag = torch.diag_embed(Hh.diagonal(dim1=-2, dim2=-1))
        Hh = diag + eps * (Hh - diag)
        W = mx.exact_generator(Hh, D)
        w = mx.osc_pair_rate(Hh, f, D)
        errs[eps] = float(((W - w)[off].abs() / w[off].abs()).max())
        # the slopes the Patankar rate consumes converge with it
        _, slope = mx.generator_source(W, f)
        assert torch.allclose(slope, mx.osc_slope(Hh, f, D), rtol=20 * eps, atol=0.0)
    for eps, err in errs.items():
        assert err / eps == pytest.approx(8.6, rel=0.05), errs  # first order, coefficient ~8.6
    assert errs[1e-4] < 1e-3


# --- 3. the physics numbers where they disagree ----------------------------------------------------


def test_the_exact_generator_at_the_decoupling_peak():
    """T = 3 MeV, y = 3.15 -- the peak of the observable transfer. The exact e-mu / e-tau entries
    are LARGE and opposite (+44.6 / -38.8), nearly cancelling to the physical e<->x rate 5.84; the
    pairwise form produces two small positive numbers instead and cannot represent that. Golden
    numbers from NEFF_MIXING_PLAN.md §0.11."""
    Hh, D = _physical(3.0, 3.15)
    W = mx.exact_generator(Hh, D)
    assert float(W[0, 1]) == pytest.approx(44.6, rel=0.02)
    assert float(W[0, 2]) == pytest.approx(-38.8, rel=0.02)
    assert float(-W[0, 0]) == pytest.approx(5.84, rel=0.02)
    assert float(W[1, 2]) == pytest.approx(663.5, rel=0.02)
    w = mx.osc_pair_rate(Hh, torch.full((3,), 0.5), D)
    assert float(w[0, 1]) > 0 and float(w[0, 2]) > 0  # pairwise: both positive, no cancellation
    assert float(w[0, 1] + w[0, 2]) == pytest.approx(3.12, rel=0.02)  # 0.53x the exact 5.84


def test_the_pairwise_closure_misses_the_observable_transfer_below_two_mev():
    """Below 2 MeV the pairwise form settles at a constant 0.133 of the exact e<->x rate -- the
    7.5x that blocks any production mixing number (§0.11 (b))."""
    f = torch.full((3,), 0.5)
    for T in (1.5, 1.0, 0.5, 0.2):
        Hh, D = _physical(T, 3.15)
        exact = float(-mx.exact_generator(Hh, D)[0, 0])
        pairwise = float(mx.osc_slope(Hh, f, D)[0])  # w_emu + w_etau = the pairwise e-row rate
        assert pairwise / exact == pytest.approx(0.133, rel=0.05), f"T={T}"


# --- 4. the two-state reduction the march needs ----------------------------------------------------


def test_the_two_state_rate_is_positive_and_never_stiff():
    """R_ex = -W_ee with f_mu = f_tau. It stays positive (a legal relaxation) and below 1.43*D
    everywhere -- so folding it into the Patankar rate leaves kappa within a factor ~2.5 of the
    collision rate. Contrast the pairwise mu-tau slope, ~64*D, which is what drove scan20's
    `_osc_frac` to 0.985 and leaked the EM sink (§0.11 (d))."""
    f = torch.full((3,), 0.5)
    worst_exact, worst_pairwise = 0.0, 0.0
    for T, y in _grid():
        Hh, D = _physical(T, y)
        d = float(D[0, 1])
        r = float(-mx.exact_generator(Hh, D)[0, 0])
        assert r > 0.0, f"non-relaxing exact rate at T={T}, y={y}"
        worst_exact = max(worst_exact, r / d)
        worst_pairwise = max(worst_pairwise, float(mx.osc_slope(Hh, f, D)[1]) / d)
    assert worst_exact <= 1.5, worst_exact
    assert worst_pairwise > 40.0, worst_pairwise  # the amplifier V8 removes


def test_the_vacuum_asymptote_of_the_two_state_rate_is_a_pmns_constant():
    """Once the vacuum term dominates H_eff, R_ex/D is a pure PMNS number, free of T and y."""
    for T in (0.2, 0.05, 0.01):
        for y in (0.3, 1.0, 3.15, 15.0):
            Hh, D = _physical(T, y)
            r = float(-mx.exact_generator(Hh, D)[0, 0]) / float(D[0, 1])
            assert r == pytest.approx(1.4275, rel=1e-3), f"T={T}, y={y}"


def test_the_two_state_source_conserves_energy_across_the_dof_split():
    """With f_diag = (f_e, f_x, f_x) the source is S_e = -R_ex*(f_e - f_x) and, per flavour,
    S_x = +R_ex/2*(f_e - f_x). The marched nu_x carries 4 dofs against nu_e's 2, so the sector
    total 2*S_e + 4*S_x vanishes identically -- exact trace conservation by construction."""
    Hh, D = _physical(2.0, 3.15)
    W = mx.exact_generator(Hh, D)
    f_e, f_x = 0.42, 0.37
    f = torch.tensor([f_e, f_x, f_x])
    S, slope = mx.generator_source(W, f)
    r_ex = float(-W[0, 0])
    assert float(S[0]) == pytest.approx(-r_ex * (f_e - f_x), rel=1e-12)
    s_x = 0.5 * float(S[1] + S[2])
    assert s_x == pytest.approx(0.5 * r_ex * (f_e - f_x), rel=1e-12)
    assert 2.0 * float(S[0]) + 4.0 * s_x == pytest.approx(0.0, abs=1e-12 * r_ex)
    assert float(slope[0]) == pytest.approx(r_ex, rel=1e-12)


SLOTS_2, SLOTS_3 = ((0,), (1, 2)), ((0,), (1,), (2,))


def test_the_species_reduction_is_the_two_state_generator_in_closed_form():
    """`reduce_generator` on the (nu_e, nu_x) slot map must be exactly

        What = [[-R, R], [R/2, -R/2]],   R = R_ex = -W_ee

    Rows sum to zero (equal occupancies a fixed point) and the DOF-weighted columns vanish (2 dofs on
    nu_e, 4 on nu_x), which is the merged march's exact energy/number conservation."""
    for T, y in _grid():
        Hh, D = _physical(T, y)
        W = mx.exact_generator(Hh, D)
        What = mx.reduce_generator(W, SLOTS_2)
        r = float(-W[0, 0])
        want = torch.tensor([[-r, r], [0.5 * r, -0.5 * r]])
        assert torch.allclose(What, want, rtol=1e-9, atol=1e-12 * max(r, 1e-300)), (T, y)
        assert float(What.sum(-1).abs().max()) <= 1e-9 * max(r, 1e-300)
        dofs = torch.tensor([2.0, 4.0])
        assert float((dofs.unsqueeze(-1) * What).sum(-2).abs().max()) <= 1e-9 * max(r, 1e-300)


def test_one_flavour_per_species_leaves_the_generator_untouched():
    Hh, D = _physical(3.0, 3.15)
    W = mx.exact_generator(Hh, D)
    assert torch.equal(mx.reduce_generator(W, SLOTS_3), W)


def test_the_reduced_own_species_rate_is_never_stiff_but_the_slot_average_is():
    """THE trap, and the reason the reduction happens on the MATRIX (NEFF_MIXING_PLAN.md §0.15).

    The merged nu_x's own-f rate is `-What_xx` = R_ex/2 <= 0.72*D -- so the flavour source can leave
    the Patankar rate, which is what makes the committed exchange zero-sum. The slot AVERAGE of the
    flavour-space `-W_aa` looks like the same thing and is ~59*D: it carries the mu-tau DIFFERENCE
    mode, which acts on f_mu - f_tau == 0 and only cancels once W's mu-tau entry is summed back in."""
    f2 = torch.tensor([0.42, 0.37])
    worst_reduced, worst_slot_average = 0.0, 0.0
    for T, y in _grid():
        Hh, D = _physical(T, y)
        d = float(D[0, 1])
        W = mx.exact_generator(Hh, D)
        _, slope = mx.generator_source(mx.reduce_generator(W, SLOTS_2), f2)
        assert bool((slope >= 0.0).all()), (T, y)  # a legal Patankar rate
        worst_reduced = max(worst_reduced, float(slope.max()) / d)
        worst_slot_average = max(worst_slot_average, 0.5 * float(-W[1, 1] - W[2, 2]) / d)
    assert worst_reduced <= 1.43, worst_reduced  # == R_ex/D, the two-state bound
    assert worst_slot_average > 40.0, worst_slot_average  # what averaging the wrong thing gives


def test_a_collisionless_node_has_no_flavour_transfer():
    """D = 0 means the off-diagonals never relax, so there is no quasi-static limit at all. That
    node is collisionless -- no collision-driven flavour transfer -- and must return exactly zero
    rather than take a singular solve down with it, without disturbing its neighbours in the batch."""
    Hh, D = _physical(3.0, 3.15)
    W = mx.exact_generator(torch.stack([Hh, Hh]), torch.stack([D, torch.zeros_like(D)]))
    assert float(W[1].abs().max()) == 0.0
    assert torch.allclose(W[0], mx.exact_generator(Hh, D), rtol=1e-10, atol=0.0)


def test_a_uniform_occupancy_shift_moves_nothing():
    """Rows summing to zero means the source sees only flavour DIFFERENCES: no spurious drift when
    all three diagonals are equal, at any (T, y)."""
    for T, y in ((10.0, 1.0), (3.0, 3.15), (0.5, 15.0)):
        Hh, D = _physical(T, y)
        W = mx.exact_generator(Hh, D)
        S, _ = mx.generator_source(W, torch.full((3,), 0.31))
        assert float(S.abs().max()) <= 1e-12 * float(W.abs().max())
