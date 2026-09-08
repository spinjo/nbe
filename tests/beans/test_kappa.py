"""Semi-implicit (Patankar) solver: the collision's own-leg relaxation rate kappa."""

import torch

from ..conftest import direct_particle
from .conftest import MockBath


def _asym_bath(particles):
    """A + B -> B + B, observing leg A (particle 0). A appears only as the observed leg, so a shift
    of A's distribution changes only f1 -- isolating the own-leg affine structure kappa
    describes."""
    return MockBath(particles, idxs_in=(0, 1), idxs_out=(1, 1))


def test_kappa_affine_identity_boson():
    """step_term(g) = step_term(g0) - kappa*(g - g0) to fp, at fixed inner-MC samples (same seed),
    which closes only if kappa's unweighted normalization matches g_live's y^2 weighting."""
    ns, nsamples, seed = 6, 400, 12345

    # distinct objects: perturbing A leaves B (the sampled legs) untouched
    pA, pB = direct_particle(), direct_particle()
    bath = _asym_bath([pA, pB])
    condition = torch.zeros(ns, pA.condition_dim)
    for p in (pA, pB):
        p.prepare(condition)
    y1 = torch.linspace(0.3, 3.0, ns)

    # Freeze the background H: it depends on A's energy density, a mild off-diagonal that Picard
    # rather than kappa carries, and the affine structure kappa describes holds at fixed H.
    H_fixed = bath.get_hubble().detach().clone()
    bath.get_hubble = lambda: H_fixed

    torch.manual_seed(seed)
    live0 = bath.get_collision_step_term(y1, nsamples, ip=0)
    g0 = pA.fit_quantity(condition, y1).reshape(-1).detach()

    # perturb only the observed leg A (uniform logit shift = mu direction); re-prepare, re-seed so
    # the inner-MC samples (B's momenta and madspace) are bit-identical -- the sole change is f1.
    gp = pA.net.generator_params
    gp.data.copy_(pA.generator.mixture.shift_log_norm(gp.data, 1e-3))
    pA.prepare(condition)
    g1 = pA.fit_quantity(condition, y1).reshape(-1).detach()

    torch.manual_seed(seed)
    live1 = bath.get_collision_step_term(y1, nsamples, ip=0)

    assert (live0.kappa > 0).all()  # boson near equilibrium: loss > gain -> kappa > 0
    assert (g1 - g0).abs().max() > 0  # the shift actually moved g
    pred = live0.step_term - live0.kappa * (g1 - g0)
    torch.testing.assert_close(live1.step_term, pred, rtol=1e-9, atol=1e-12)


def test_kappa_accumulate_is_finite_and_same_shape():
    """The chunked reduction returns a finite, non-negative kappa of the same shape at any
    accumulate; the two draws are independent, so this is not a value claim."""
    ns, nsamples = 4, 128
    pA, pB = direct_particle(), direct_particle()
    bath = _asym_bath([pA, pB])
    condition = torch.zeros(ns, pA.condition_dim)
    for p in (pA, pB):
        p.prepare(condition)
    y1 = torch.linspace(0.5, 2.0, ns)
    torch.manual_seed(7)
    single = bath.get_collision_step_term(y1, nsamples * 3, ip=0, accumulate=1)
    torch.manual_seed(7)
    acc = bath.get_collision_step_term(y1, nsamples, ip=0, accumulate=3)
    # same total budget, different reduction grouping -> statistically consistent, both finite
    assert torch.isfinite(acc.kappa).all() and (acc.kappa >= 0).all()
    assert single.kappa.shape == acc.kappa.shape
