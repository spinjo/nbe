"""Semi-implicit (Patankar) solver: the collision's own-leg relaxation rate kappa.

Decisive test: at fixed inner-MC samples the per-outer step term is EXACTLY affine in the observed
leg's own g, with slope -kappa. Wrong y^2-weight bookkeeping in kappa's normalization breaks this
identity -- the one silent-break point of the design."""

import torch

from beans.bath import Bath, CollisionTerm
from beans.ode.schemes import BDF2, CrankNicolson, ImplicitEuler, SchemeInputs
from beans.particle import LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


class _ConstAmpCollision(CollisionTerm):
    """Constant positive amplitude; keeps the real get_Lambda (kappa = L -+ G exactly)."""

    def get_amplitude(self, p):
        s = p[..., 0, 0]
        return torch.ones_like(s), torch.zeros_like(s)


class _AsymBath(Bath):
    """A + B -> B + B, observing leg A (particle 0). A appears ONLY as the observed leg, so a shift of
    A's distribution changes only f1 -- isolating the own-leg affine structure kappa describes."""

    def __init__(self, particles):
        super().__init__(particles, mP=1e10, mass0=1.0)
        proc = _ConstAmpCollision(idxs_in=(0, 1), idxs_out=(1, 1), particles=particles)
        self.process_list = [proc]
        self.process_list_by_particle = {0: [proc]}


def _boson(n_dist=8):
    return LearnedParticle(
        condition_dim=0,
        mass=0.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )


def test_kappa_affine_identity_boson():
    """step_term(g) = step_term(g0) - kappa*(g - g0) to fp, at fixed inner-MC samples (same seed).

    Guards kappa's normalization/weighting: kappa is stamped UNWEIGHTED while g_live is the y^2-weighted
    fit quantity, and the identity closes only if that bookkeeping is consistent."""
    torch.set_default_dtype(torch.float64)
    ns, nsamples, seed = 6, 400, 12345

    pA, pB = (
        _boson(),
        _boson(),
    )  # distinct objects: perturbing A leaves B (the sampled legs) untouched
    bath = _AsymBath([pA, pB])
    condition = torch.zeros(ns, pA.condition_dim)
    for p in (pA, pB):
        p.prepare(condition)
    y1 = torch.linspace(0.3, 3.0, ns)

    # Freeze the background H: it depends on A's energy density, a mild off-diagonal that Picard (not
    # kappa) carries; the own-leg affine structure kappa describes is at FIXED H. Isolate it here.
    H_fixed = bath.get_hubble().detach().clone()
    bath.get_hubble = lambda: H_fixed

    torch.manual_seed(seed)
    live0 = bath.get_collision_step_term(y1, nsamples, ip=0)
    g0 = pA.fit_quantity(condition, y1).reshape(-1).detach()

    # perturb ONLY the observed leg A (uniform logit shift = mu direction); re-prepare, re-seed so the
    # inner-MC samples (B's momenta + madspace) are bit-identical -- the sole change is f1.
    gp = pA.net.generator_params
    gp.data.copy_(pA.generator.generator.shift_log_norm(gp.data, 1e-3))
    pA.prepare(condition)
    g1 = pA.fit_quantity(condition, y1).reshape(-1).detach()

    torch.manual_seed(seed)
    live1 = bath.get_collision_step_term(y1, nsamples, ip=0)

    assert (live0.kappa > 0).all()  # boson near equilibrium: loss > gain -> kappa > 0
    assert (g1 - g0).abs().max() > 0  # the shift actually moved g
    pred = live0.step_term - live0.kappa * (g1 - g0)
    torch.testing.assert_close(live1.step_term, pred, rtol=1e-9, atol=1e-12)


def test_kappa_populated_and_nonnegative():
    """kappa is a (Ns,) tensor, finite, clamped >= 0."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    ns, nsamples = 5, 256
    pA, pB = _boson(), _boson()
    bath = _AsymBath([pA, pB])
    condition = torch.zeros(ns, pA.condition_dim)
    for p in (pA, pB):
        p.prepare(condition)
    y1 = torch.linspace(0.5, 2.5, ns)
    live = bath.get_collision_step_term(y1, nsamples, ip=0)
    assert live.kappa.shape == (ns,)
    assert torch.isfinite(live.kappa).all()
    assert (live.kappa >= 0).all()


def test_kappa_accumulate_is_finite_and_same_shape():
    """The chunked reduction returns a usable kappa at any `accumulate`. Not a value claim: the two
    draws are independent inner-MC samples and differ by ~9% at this budget."""
    torch.set_default_dtype(torch.float64)
    ns, nsamples = 4, 128
    pA, pB = _boson(), _boson()
    bath = _AsymBath([pA, pB])
    condition = torch.zeros(ns, pA.condition_dim)
    for p in (pA, pB):
        p.prepare(condition)
    y1 = torch.linspace(0.5, 2.0, ns)
    torch.manual_seed(7)
    single = bath.get_collision_step_term(y1, nsamples * 3, ip=0, accumulate=1)
    torch.manual_seed(7)
    acc = bath.get_collision_step_term(y1, nsamples, ip=0, accumulate=3)
    # same total sample budget, different reduction grouping -> statistically consistent, both finite
    assert torch.isfinite(acc.kappa).all() and (acc.kappa >= 0).all()
    assert single.kappa.shape == acc.kappa.shape


class _MockStep:
    def __init__(self, step_term, std, kappa=None):
        self.step_term = step_term
        self.std = std
        self.kappa = kappa


def test_scheme_kappa_none_is_plain():
    """kappa=None (or g_live=None) => exact plain-Picard target for every implicit scheme."""
    torch.set_default_dtype(torch.float64)
    N, h = 4, 0.1
    g_minus = torch.linspace(1.0, 2.0, N)
    live = _MockStep(torch.full((N,), 0.3), torch.full((N,), 0.05))
    for sch, kw in [
        (ImplicitEuler(), {}),
        (
            CrankNicolson(),
            dict(g_minus2=g_minus - 0.1, dlogx_prev=h, g_minus3=g_minus - 0.2, dlogx_prev2=h),
        ),
        (BDF2(), dict(g_minus2=g_minus - 0.1, dlogx_prev=h)),
    ]:
        plain = sch.build(SchemeInputs(g_minus, live, dlogx=h, **kw))
        also = sch.build(SchemeInputs(g_minus, live, dlogx=h, kappa=None, g_live=g_minus, **kw))
        torch.testing.assert_close(plain[0], also[0])


def test_scheme_patankar_same_fixed_point():
    """Evaluated at the converged g_live (= the plain target), the Patankar target EQUALS it: the
    rearrangement is an identity, so the fixed point is unchanged."""
    torch.set_default_dtype(torch.float64)
    N, h = 5, 0.2
    g_minus = torch.linspace(0.5, 1.5, N)
    s = torch.full((N,), 0.4)
    kappa = torch.full((N,), 3.0e3)  # deep-coupling h*kappa >> 1
    live = _MockStep(s, torch.full((N,), 0.05), kappa=kappa)
    plain_target = g_minus + h * s  # implicit-Euler fixed point for a g-independent mock s
    pat = ImplicitEuler().build(
        SchemeInputs(g_minus, live, dlogx=h, kappa=kappa, g_live=plain_target)
    )
    torch.testing.assert_close(pat[0], plain_target)


def test_scheme_patankar_drift_damped_std_plain():
    """At g_live == g_minus the committed drift g_target - g_minus = h*s/(1+h*kappa) is damped by the
    Patankar factor (noise suppression lives HERE, in the state), while the returned std stays the PLAIN
    scheme noise scale h*live.std (NOT divided) -- so the stepper's chi2/fres/PI gates keep their scale."""
    torch.set_default_dtype(torch.float64)
    N, h = 3, 0.2
    g_minus = torch.linspace(0.5, 1.5, N)
    s = torch.full((N,), 0.4)
    kappa = torch.full((N,), 1.0e4)
    live = _MockStep(s, torch.full((N,), 1.0), kappa=kappa)
    g_target, std, _, _ = ImplicitEuler().build(
        SchemeInputs(g_minus, live, dlogx=h, kappa=kappa, g_live=g_minus)
    )
    torch.testing.assert_close(g_target - g_minus, h * s / (1.0 + h * kappa))  # damped drift
    torch.testing.assert_close(std, h * live.std)  # PLAIN std, not divided
