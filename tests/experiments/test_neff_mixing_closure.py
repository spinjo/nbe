"""The V6 adiabatic closure (NEFF_MIXING_PLAN.md §v6.1): the quasi-static off-diagonal attractor,
the trace-free oscillation source it induces on the diagonals, and the PSD guard.

Everything here is closed-form -- no particles, no Monte Carlo -- so it is cheap and exact.
"""

import math

import pytest
import torch

from experiments.neff import mixing as mx


@pytest.fixture(autouse=True)
def dtype64():
    torch.set_default_dtype(torch.float64)
    yield


def _state(seed=0, batch=7, gap=1e3):
    """A random symmetric H_eff/H with a controlled diagonal spread, plus random diagonals.

    `gap` sets the size of the diagonal splittings Delta relative to the off-diagonal h, i.e. how
    deeply adiabatic the state is; the march measures gap/H >= 2.1e3 (F6)."""
    torch.manual_seed(seed)
    h = torch.randn(batch, 3, 3)
    Hh = 0.5 * (h + h.transpose(-1, -2))
    diag = gap * torch.tensor([1.0, -0.3, 0.7]) + torch.randn(batch, 3)
    Hh = Hh - torch.diag_embed(Hh.diagonal(dim1=-2, dim2=-1)) + torch.diag_embed(diag)
    f = torch.rand(batch, 3) * 0.5 + 0.2
    D = torch.rand(batch, mx.N_COMPONENTS) * 3.0
    return Hh, f, D


def test_attractor_zeroes_the_damped_oscillation_balance():
    # F*_ab must solve -i(Delta F_ab + h dF) - D F_ab = 0 for every pair
    Hh, f, D9 = _state()
    D = mx.damping_matrix(D9)
    real, imag = mx.attractor(Hh, f, D)
    for a, b, part in mx.COMPONENTS:
        if a == b or part != "R":
            continue
        delta = Hh[:, a, a] - Hh[:, b, b]
        dF = f[:, b] - f[:, a]
        res_re = -(delta * -imag[:, a, b]) - D[:, a, b] * real[:, a, b]  # Re[-i(...)] = Im-part
        res_im = -(delta * real[:, a, b] + Hh[:, a, b] * dF) - D[:, a, b] * imag[:, a, b]
        scale = (real[:, a, b].abs() + imag[:, a, b].abs()).clamp(min=1e-300) * delta.abs()
        assert float((res_re.abs() / scale).max()) < 1e-12
        assert float((res_im.abs() / scale).max()) < 1e-12


def test_attractor_agrees_with_the_validated_osc_step_algebra_when_a_pair_decouples():
    # With only ONE coupled pair (h_02 = h_12 = 0) the 2x2 restriction is EXACT, so the closure must
    # reproduce the full commutator algebra: the oscillation RHS of each off-diagonal equals the
    # +D*F_ab that cancels it.
    Hh, f, D9 = _state()
    Hh[:, 0, 2] = Hh[:, 2, 0] = Hh[:, 1, 2] = Hh[:, 2, 1] = 0.0
    D = mx.damping_matrix(D9)
    real, imag = mx.attractor(Hh, f, D)
    g = mx.from_matrices(real + torch.diag_embed(f), imag)
    rhs = mx.osc_step(g, Hh, torch.ones(Hh.shape[0]))
    for k, (a, b, part) in enumerate(mx.COMPONENTS):
        if a == b:
            continue
        want = D[:, a, b] * (real if part == "R" else imag)[:, a, b]
        # rtol is loose only because osc_step forms Delta*I as a difference of two O(H_aa) terms,
        # and here H_aa/D ~ 1e3: the cancellation is in the reference algebra, not in the closure
        assert torch.allclose(rhs[:, k], want, rtol=1e-6, atol=1e-300)


def test_pairwise_closure_residual_is_first_order_in_the_mixing_strength():
    # The honest limitation (NEFF_MIXING_PLAN.md §v6.3): with all three pairs coupled, the pairwise
    # attractor leaves a residual from the third-flavour terms of the commutator, first order in
    # h/Delta. Halving h must halve the relative residual.
    def residual(scale):
        Hh, f, D9 = _state()
        d = Hh.diagonal(dim1=-2, dim2=-1)
        Hh = scale * (Hh - torch.diag_embed(d)) + torch.diag_embed(d)
        D = mx.damping_matrix(D9)
        real, imag = mx.attractor(Hh, f, D)
        g = mx.from_matrices(real + torch.diag_embed(f), imag)
        rhs = mx.osc_step(g, Hh, torch.ones(f.shape[0]))
        num, den = 0.0, 0.0
        for k, (a, b, part) in enumerate(mx.COMPONENTS):
            if a == b:
                continue
            want = D[:, a, b] * (real if part == "R" else imag)[:, a, b]
            num = max(num, float((rhs[:, k] - want).abs().max()))
            den = max(den, float(want.abs().max()))
        return num / den

    r1, r2 = residual(1.0), residual(0.5)
    assert r1 < 1.0  # perturbative to begin with
    assert r2 == pytest.approx(0.5 * r1, rel=0.15)  # ...and first order in h


def test_symmetries_of_the_attractor():
    Hh, f, D9 = _state()
    real, imag = mx.attractor(Hh, f, mx.damping_matrix(D9))
    assert torch.allclose(real, real.transpose(-1, -2))  # R symmetric
    assert torch.allclose(imag, -imag.transpose(-1, -2))  # I antisymmetric
    assert float(real.diagonal(dim1=-2, dim2=-1).abs().max()) == 0.0
    assert float(imag.diagonal(dim1=-2, dim2=-1).abs().max()) == 0.0


def test_oscillation_source_is_trace_free_and_matches_the_algebra():
    Hh, f, D9 = _state()
    D = mx.damping_matrix(D9)
    S = mx.osc_source(Hh, f, D)
    # trace conservation: exact up to summation roundoff (the pair terms cancel identically)
    assert float(S.sum(-1).abs().max()) < 1e-14 * float(S.abs().max())
    # and S IS the diagonal block of the oscillation RHS evaluated at the attractor
    real, imag = mx.attractor(Hh, f, D)
    g = mx.from_matrices(real + torch.diag_embed(f), imag)
    rhs = mx.osc_step(g, Hh, torch.ones(Hh.shape[0]))
    assert torch.allclose(S, rhs[:, list(mx.DIAG_COMPONENTS)], rtol=1e-10, atol=1e-16)


def test_transfer_runs_from_the_fuller_flavour_to_the_emptier_one():
    Hh = torch.tensor([[[10.0, 1.0, 0.0], [1.0, -10.0, 0.0], [0.0, 0.0, 30.0]]])
    D = mx.damping_matrix(torch.full((1, mx.N_COMPONENTS), 0.5))
    for fa, fb in ((0.2, 0.6), (0.6, 0.2)):
        f = torch.tensor([[fa, fb, 0.4]])
        S = mx.osc_source(Hh, f, D)
        assert float(S[0, 0]) * (fb - fa) > 0.0  # a gains iff b is fuller
        assert float(S[0, 0]) == pytest.approx(-float(S[0, 1]), rel=1e-12)


def test_delta_dominant_limit_is_the_D_free_attractor():
    # D=None is the Delta >> D limit the kernels use; its error is O((D/Delta)^2) on R, and it
    # drops an I* that is O(D/Delta) of R*
    Hh, f, D9 = _state(gap=1e3)
    D = mx.damping_matrix(D9)
    R_full, I_full = mx.attractor(Hh, f, D)
    R_lim, I_lim = mx.attractor(Hh, f)
    assert float(I_lim.abs().max()) == 0.0
    off = ~torch.eye(3, dtype=torch.bool).expand_as(R_full)
    rel_R = ((R_lim - R_full).abs() / R_full.abs().clamp(min=1e-300))[off].max()
    ratio = (
        D.abs()
        / (
            Hh.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
            - Hh.diagonal(dim1=-2, dim2=-1).unsqueeze(-2)
        ).abs()
    )[off].max()
    assert float(rel_R) < 3.0 * float(ratio) ** 2
    rel_I = (I_full.abs() / R_full.abs().clamp(min=1e-300))[off].max()
    assert float(rel_I) < 3.0 * float(ratio)


def test_psd_clamp_binds_at_small_splittings_and_reports_it():
    # a near-degenerate pair drives the perturbative attractor past the Cauchy-Schwarz bound
    Hh = torch.tensor([[[1.0, 1.0, 0.0], [1.0, 1.0 + 1e-6, 0.0], [0.0, 0.0, 50.0]]])
    f = torch.tensor([[0.5, 0.1, 0.3]])
    real, imag = mx.attractor(Hh, f)
    mag0 = (real**2 + imag**2).sqrt()
    assert float(mag0[0, 0, 1]) > math.sqrt(0.5 * 0.1)  # unclamped: PSD violated
    assert mx.psd_clamp(real, imag, f)[2] is None  # the fraction is a device sync: opt-in only
    Rc, Ic, frac = mx.psd_clamp(real, imag, f, with_frac=True)
    assert frac > 0.0
    # BOTH bounds hold afterwards: pairwise Cauchy-Schwarz and the Gershgorin row sum that actually
    # buys PSD. Here the row sum is the binding one (it is the stricter of the two).
    mag = (Rc**2 + Ic**2).sqrt()
    d = f.clamp(min=0.0, max=1.0)
    assert bool((mag <= (d.unsqueeze(-1) * d.unsqueeze(-2)).sqrt() * (1 + 1e-12)).all())
    assert bool((mag.sum(-1) <= torch.minimum(d, 1.0 - d) * (1 + 1e-12)).all())
    assert float(torch.linalg.eigvalsh(torch.diag_embed(f) + Rc).min()) >= -1e-12
    # the clamp only rescales: direction and symmetries survive
    assert torch.allclose(Rc, Rc.transpose(-1, -2))
    assert torch.allclose(Ic, -Ic.transpose(-1, -2))
    # ...and it never touches the source, which is computed from its own expression
    D = mx.damping_matrix(torch.full((1, mx.N_COMPONENTS), 0.5))
    assert float(mx.osc_source(Hh, f, D).sum(-1).abs().max()) < 1e-14


def test_every_moment_of_the_source_cancels_on_a_shared_grid():
    # the a<->b cancellation is pointwise in y, so any y-weighted moment of the sum vanishes too:
    # number (y^2) and energy (y^3, massless nu) transfer between flavours without a net flow
    Hh, f, D9 = _state(seed=3, batch=64)
    y = torch.linspace(0.05, 12.0, 64)
    S = mx.osc_source(Hh, f, mx.damping_matrix(D9))
    scale = float(S.abs().max()) * S.shape[0]
    for power in (2, 3):
        moment = float((y**power * S.sum(-1)).sum().abs())
        assert moment < 1e-13 * float((y**power).max()) * scale


def test_per_species_damping_draws_break_the_cancellation_only_at_the_noise_level():
    """The exact trace cancellation is a property of ONE evaluation: one shared y, one shared D.

    In the march each diagonal estimates its own D by Monte Carlo on its own outer draw, so what
    survives is a statistical residual, not roundoff (NEFF_MIXING_PLAN.md §0.5 F-R1). Locked here so
    the doc's older "sum_a S_a at roundoff over the march" wording cannot come back.
    """
    Hh, f, D9 = _state(seed=4, batch=32)
    shared = mx.osc_source(Hh, f, mx.damping_matrix(D9))
    assert float(shared.sum(-1).abs().max()) < 1e-14 * float(shared.abs().max())

    torch.manual_seed(5)
    eps = 0.05  # a 5% MC spread on each species' own estimate of the same D
    per_species = [
        mx.osc_source(Hh, f, mx.damping_matrix(D9 * (1.0 + eps * torch.randn_like(D9))))[..., a]
        for a in range(3)
    ]
    resid = torch.stack(per_species, dim=-1).sum(-1).abs().max()
    assert float(resid) > 1e-6 * float(shared.abs().max())  # NOT roundoff...
    assert float(resid) < 5.0 * eps * float(shared.abs().max())  # ...but bounded by the D noise


def test_vacuum_domination_is_the_documented_failure_mode():
    """h/Delta -- not D/Delta -- is what the pairwise attractor expands in (§0.5 F-R3).

    With the matter potentials switched off the physical PMNS angles are LARGE, so h ~ Delta and the
    closure stops being perturbative: the PSD guard binds. The trace still cancels exactly, so
    N_eff survives; the per-flavour spectra there are basis artifacts, which is the scope limit.
    """
    c = mx.Couplings(GF=1.1664e-11)
    y = torch.linspace(1.0, 5.0, 8)
    Hh = mx.h_eff(y, c.vacuum(1.0), 0.0, torch.zeros(3, 3), c.c_w(1.0), c.c_z(1.0))
    Hh = 0.5 * (Hh + Hh.transpose(-1, -2))
    f = torch.stack([0.5 / (1.0 + y / 3.0), 0.3 / (1.0 + y / 3.0), 0.2 / (1.0 + y / 3.0)], dim=-1)

    h, delta, _ = mx._pair_terms(Hh, f)
    eye = torch.eye(3)
    assert float((h.abs() / delta.abs().clamp(min=1e-300) * (1 - eye)).max()) > 0.3

    real, imag = mx.attractor(Hh, f)
    _, _, frac = mx.psd_clamp(real, imag, f, with_frac=True)
    assert frac > 0.0  # the guard is what stands between this regime and a non-PSD state
    D = mx.damping_matrix(torch.rand(len(y), mx.N_COMPONENTS))
    S = mx.osc_source(Hh, f, D)
    assert float(S.sum(-1).abs().max()) < 1e-14 * float(S.abs().max())


def test_no_oscillation_leaves_the_state_exactly_diagonal():
    # osc_scale = 0 kills the vacuum term; H_eff is then diagonal, so h = 0 and both the closure
    # and its source vanish identically (the V1 null)
    Hh, f, D9 = _state()
    Hh = torch.diag_embed(Hh.diagonal(dim1=-2, dim2=-1))
    real, imag = mx.attractor(Hh, f, mx.damping_matrix(D9))
    assert float(real.abs().max()) == 0.0 and float(imag.abs().max()) == 0.0
    assert float(mx.osc_source(Hh, f, mx.damping_matrix(D9)).abs().max()) == 0.0


def test_damping_matrix_places_every_pair():
    kappa = torch.arange(1.0, 1.0 + mx.N_COMPONENTS).reshape(1, -1)
    D = mx.damping_matrix(kappa)
    assert torch.allclose(D, D.transpose(-1, -2))
    assert float(D.diagonal(dim1=-2, dim2=-1).abs().max()) == 0.0
    for k, (a, b, part) in enumerate(mx.COMPONENTS):
        if a != b and part == "R":  # the R component of a pair carries the shared damping (§1.4)
            assert float(D[0, a, b]) == float(kappa[0, k])


def test_bennett_dfit_hits_its_stated_asymptotes():
    # Bennett et al. 2012.02726 eq. (B.11): d(s) -> 129.875 as s -> 0, -> 100.999 as s -> inf
    assert float(mx.bennett_dfit(torch.tensor(1e-6))) == pytest.approx(129.875, rel=1e-4)
    assert float(mx.bennett_dfit(torch.tensor(1e4))) == pytest.approx(100.999, rel=1e-4)
    s = torch.logspace(-4, 3, 400)  # the interval the fit is quoted for
    d = mx.bennett_dfit(s)
    # "a number of order 100" throughout; the published fit dips to ~94.5 around s ~ 3, below the
    # range their figure 7 appears to span -- a property of eq. (B.11), not of our transcription
    assert bool(((d > 90.0) & (d < 130.0)).all())
    assert float(d.min()) == pytest.approx(94.5, abs=0.5)
