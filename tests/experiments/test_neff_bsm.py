"""BSM scenario iia (arXiv:2603.22391): the extra massive equilibrium bosons (phi, A') folded into
the EM bath through BSMEMParticle, and the entropy reference that validates them. Fast, CPU-only, no
experiment is constructed (standing no-heavy-e2e preference)."""

import math
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from beans.conditioning import ConditionPrior, LinearAxis, LogAxis
from beans.mlp import MLP
from beans.particle import EquilibriumParticle, boson_rho_P
from experiments.neff.analytic import (
    T_EM_ASYMPTOTE,
    em_asymptote,
    em_temperature_entropy,
    make_electron,
)
from experiments.neff.bath import NeffBathBase
from experiments.neff.particle import BSMEMParticle, EMParticle

ME = 0.51099895
# the paper's chi^2 minimum: phi at 10 MeV, A' at r = 2.01
PHI_AP = [{"dofs": 2, "mass": 10.0, "is_boson": True}, {"dofs": 3, "mass": 20.1, "is_boson": True}]


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def _flux_groups(condition, min_rows=0):
    """_flux_groups off an instance-free stub, with the warn path satisfied but silent. min_rows=0
    keeps every column in the stratum key (the shipped default is `flux_min_rows`)."""
    stub = SimpleNamespace(condition=condition, flux_min_rows=min_rows, _flux_rows_warned=True)
    return NeffBathBase._flux_groups(stub, stub)


_MLP_HEAD = partial(MLP, hidden_channels=8, hidden_layers=2, activation="tanh")


def _em_kwargs(qed_order=0, num_quad=64):
    return dict(
        mass=ME,
        is_boson=False,
        temperature=1.0,
        dofs=4,
        mass0=ME,
        num_quad=num_quad,
        n_dist=100,
        photon_dofs=2,
        quadrature="hermgauss",
        qed_order=qed_order,
    )


def _ref_electron():
    return make_electron(ME, ME, 4, num_quad=64)


# --- the closed-form Bose (rho, P) helper -------------------------------------------------------


def test_boson_rho_P_matches_the_equilibrium_moment_branch():
    """The helper must be the SAME series EquilibriumParticle marches, or the entropy reference stops
    isolating the integrator. It only differs in shape handling (vmap-safe, batch-rank agnostic)."""
    boson = EquilibriumParticle(
        mass=1.0, is_boson=True, temperature=1.0, dofs=3, mass0=1.0, n_dist=100
    )
    for w in (0.02, 0.1, 0.5, 3.0, 20.0):
        T = torch.tensor([[1.7]])
        m = torch.tensor([[1.7 * w]])
        zero = torch.zeros_like(T)
        _, _, rho_ref, P_ref = boson._get_equi_moments(
            temperature=T, chemical_potential=zero, mass=m
        )
        rho, P = boson_rho_P(T, m, 3.0, boson.k.reshape(-1))
        assert float(rho) == pytest.approx(float(rho_ref), rel=1e-12), w
        assert float(P) == pytest.approx(float(P_ref), rel=1e-12), w


def test_boson_rho_P_massless_limit():
    """m/T -> 0: rho = g pi^2/30 T^4 and P = rho/3. Pins the prefactor and the k-sum normalization."""
    k = torch.arange(1, 101).double()
    T = torch.tensor(2.0)
    rho, P = boson_rho_P(T, torch.tensor(1e-4), 2.0, k)
    assert rho.shape == () and P.shape == ()
    assert float(rho) == pytest.approx(2.0 * math.pi**2 / 30 * 2.0**4, rel=1e-5)
    assert float(P) == pytest.approx(float(rho) / 3, rel=1e-6)


def test_boson_rho_P_shapes_scalar_and_batch():
    """The natgrad surface calls it under vmap (scalar T, m) and prepare() calls it at (n,); an (n, 1)
    return would broadcast the stored moments out to (n, n) -- the QED trap."""
    k = torch.arange(1, 51).double()
    T = torch.full((5,), 1.3)
    m = torch.full((5,), 0.7)
    rho, P = boson_rho_P(T, m, 2.0, k)
    assert rho.shape == (5,) and P.shape == (5,)
    rho0, _ = boson_rho_P(T[0], m[0], 2.0, k)
    assert rho0.shape == () and float(rho[0]) == float(rho0)


def test_boson_rho_P_vmap_and_grad_compose():
    """The Jacobian of the EM fit surface is assembled per-sample under vmap, so d rho/dT must survive
    vmap(grad(.)) and match a central difference."""
    k = torch.arange(1, 21).double()

    def rho_of_T(T, m):
        return boson_rho_P(T, m, 2.0, k)[0]

    T = torch.tensor([0.8, 1.3, 2.5])
    m = torch.tensor([0.4, 1.1, 0.2])
    g = torch.func.vmap(torch.func.grad(rho_of_T))(T, m)
    assert torch.isfinite(g).all() and (g > 0).all()  # rho grows with T at fixed mass
    h = 1e-6
    fd = (
        torch.stack([rho_of_T(t + h, mi) for t, mi in zip(T, m, strict=True)])
        - torch.stack([rho_of_T(t - h, mi) for t, mi in zip(T, m, strict=True)])
    ) / (2 * h)
    assert torch.allclose(g, fd, rtol=1e-6)


def test_boson_rho_P_underflows_cleanly_at_large_mass():
    """The march reaches m/T ~ 1e2-1e5 in the frozen tail: the Bessel series must decay to zero with
    finite gradients, not NaN (which would poison the whole EM solve)."""
    k = torch.arange(1, 101).double()
    T = torch.tensor(1.0, requires_grad=True)
    rho, P = boson_rho_P(T, torch.tensor(300.0), 2.0, k)
    assert torch.isfinite(rho) and torch.isfinite(P) and 0.0 <= float(rho.detach()) < 1e-100
    (rho + P).backward()
    assert torch.isfinite(T.grad)
    rho_far, P_far = boson_rho_P(torch.tensor(1.0), torch.tensor(1e4), 2.0, k)
    assert float(rho_far) == 0.0 and float(P_far) == 0.0


# --- BSMEMParticle ------------------------------------------------------------------------------


def test_no_bsm_species_is_bit_identical_to_emparticle():
    """The SM path must be untouched: every neff Run A/B/C number has to survive the new class."""
    condition0, y = torch.zeros(1, 0), torch.ones(1, 3)
    for qed in (0, 3):
        em = EMParticle(**_em_kwargs(qed))
        bsm = BSMEMParticle(**_em_kwargs(qed), bsm_species=[])
        for p in (em, bsm):
            p.set_logx(-1.0)
            p.prepare(condition0)
        assert torch.equal(em.energy_density, bsm.energy_density)
        assert torch.equal(em.pressure_density, bsm.pressure_density)
        assert torch.equal(em.fit_quantity(condition0, y), bsm.fit_quantity(condition0, y))
        assert bsm.bsm_reference() is None


def test_bsm_terms_land_in_the_fit_quantity_and_the_moments_exactly_once():
    """The two touch points must stay in step: the fit quantity drives the T <-> rho_EM inversion, the
    moments drive the trace source and Hubble. A term in one but not the other is a silent leak."""
    condition0, y = torch.zeros(1, 0), torch.ones(1, 3)
    p = BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP)
    ref = EMParticle(**_em_kwargs())
    for q in (p, ref):
        q.set_logx(-1.5)
        q.prepare(condition0)
    rho_b, P_b = p.bsm_rho_P(p.get_temperature(), p.mass)
    assert float(rho_b) > 0.1 * float(ref.energy_density)  # the term is not accidentally ~0 here
    assert torch.allclose(p.energy_density, ref.energy_density + rho_b, rtol=1e-14)
    assert torch.allclose(p.pressure_density, ref.pressure_density + P_b, rtol=1e-14)
    assert float(p.fit_quantity(condition0, y)[0]) == pytest.approx(
        float(ref.fit_quantity(condition0, y)[0]) + float(rho_b), rel=1e-14
    )


def test_bsm_moments_stay_per_rho_shaped():
    condition0 = torch.zeros(3, 0)
    p = BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP)
    p.set_logx(-1.0)
    p.prepare(condition0)
    assert p.energy_density.shape == (3,) and p.pressure_density.shape == (3,)


def test_bsm_mass_is_comoving_relative_to_the_electron():
    """`mass` is the only carrier of the x-clock inside the vmapped surface, so the BSM comoving mass
    must be mass * (m_i/m_e). With mass0 = m_e the comoving electron mass is exp(logx) itself."""
    logx = -1.3
    p = BSMEMParticle(**_em_kwargs(), bsm_species=[{"dofs": 2, "mass": 7.0, "is_boson": True}])
    p.set_logx(logx)
    p.prepare(torch.zeros(1, 0))
    assert float(p.mass) == pytest.approx(math.exp(logx), rel=1e-14)
    expect = boson_rho_P(p.get_temperature(), p.mass * (7.0 / ME), 2.0, p._bsm_k)
    got = p.bsm_rho_P(p.get_temperature(), p.mass)
    assert float(got[0]) == float(expect[0]) and float(got[1]) == float(expect[1])


def test_only_massive_bosons_are_accepted():
    with pytest.raises(AssertionError, match="bosonic"):
        BSMEMParticle(**_em_kwargs(), bsm_species=[{"dofs": 2, "mass": 1.0, "is_boson": False}])
    with pytest.raises(AssertionError, match="massless"):
        BSMEMParticle(**_em_kwargs(), bsm_species=[{"dofs": 2, "mass": 0.0, "is_boson": True}])


# --- the entropy reference ----------------------------------------------------------------------


def test_entropy_reference_tracks_the_bsm_eos():
    """max|T_EM - T_ref| only measures the integrator if the reference carries the march's own extra
    species (the qed= precedent). It also gives the x -> infinity asymptote, which is no longer the
    ideal (11/4)^(1/3) once phi and A' dump their entropy."""
    electron = _ref_electron()
    bsm = BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP).bsm_reference()
    a_sm = em_asymptote(electron, logx0=-4.6, me=ME, mass0=ME, dofs_g=2)
    a_bsm = em_asymptote(electron, logx0=-4.6, me=ME, mass0=ME, dofs_g=2, bsm=bsm)
    # the SM asymptote is (11/4)^(1/3) up to the finite-x0 electron mass, which it thereby measures
    assert a_sm == pytest.approx(T_EM_ASYMPTOTE, rel=1e-4)
    assert a_sm != T_EM_ASYMPTOTE
    # A' is already semi-relativistic at x0 (m/T = 0.4), so the fully relativistic (21/4)^(1/3) is an
    # upper bound the 10 MeV point does not reach
    assert a_sm < a_bsm < (21.0 / 4.0) ** (1.0 / 3.0)
    T_end = em_temperature_entropy(
        12.0,
        logx0=-4.6,
        me=ME,
        mass0=ME,
        dofs_e=4,
        dofs_g=2,
        electron=electron,
        num_quad=64,
        bsm=bsm,
    )
    assert T_end == pytest.approx(a_bsm, rel=1e-12)


def test_entropy_bisection_brackets_a_root_above_the_sm_window():
    """The old fixed [T0, 1.5 T0] bracket returned 1.5 SILENTLY once the root moved past it, which BSM
    dofs do (up to (21/4)^(1/3) = 1.738)."""
    light = [
        {"dofs": 2, "mass": 1e-3, "is_boson": True},
        {"dofs": 3, "mass": 2e-3, "is_boson": True},
    ]
    bsm = BSMEMParticle(**_em_kwargs(), bsm_species=light).bsm_reference()
    T_end = em_temperature_entropy(
        20.0,
        logx0=-4.6,
        me=ME,
        mass0=ME,
        dofs_e=4,
        dofs_g=2,
        electron=_ref_electron(),
        num_quad=64,
        bsm=bsm,
    )
    assert T_end > 1.5  # the old bracket's ceiling
    assert T_end == pytest.approx((21.0 / 4.0) ** (1.0 / 3.0), rel=2e-4)


def test_entropy_reference_without_bsm_is_unchanged():
    """bsm=None must reproduce the archived SM curve exactly (bit-identical, not just close)."""
    electron = _ref_electron()
    kw = dict(logx0=-4.6, me=ME, mass0=ME, dofs_e=4, dofs_g=2, electron=electron, num_quad=64)
    for logx in (-4.0, 0.0, 3.0):
        assert em_temperature_entropy(logx, **kw) == em_temperature_entropy(logx, **kw, bsm=None)
    assert em_temperature_entropy(6.9, **kw) == pytest.approx(T_EM_ASYMPTOTE, rel=1e-4)


_MASS_PRIOR = ConditionPrior(mass=LogAxis(0.3))


# --- Phase 1: conditioning over m_phi -----------------------------------------------------------


def test_conditional_em_head_is_the_config_mlp_starting_at_T0():
    """condition_dim>0 routes the configured MLP factory into the head, with the output layer zeroed so
    T(condition) = T0 at construction exactly like the direct parameter's init_scale=0; its solve is
    undamped (solver_diag_shift) because it runs to the noise-free tolerance."""
    p = EMParticle(**_em_kwargs(), condition_dim=1, net=_MLP_HEAD, condition_prior=_MASS_PRIOR)
    assert isinstance(p.net, MLP)
    p.set_logx(-1.0)
    condition = torch.tensor([[-1.0], [0.0], [0.7]])
    p.prepare(condition)
    assert torch.equal(p.get_temperature(), torch.full((3,), 1.0).double())
    assert p.solver_diag_shift == pytest.approx(1e-12)


def test_photon_can_share_a_conditional_em_head():
    """The photon shares the electron's temperature DOF by object identity; that branch used to be
    reachable only at condition_dim=0."""
    em = EMParticle(**_em_kwargs(), condition_dim=1, net=_MLP_HEAD, condition_prior=_MASS_PRIOR)
    photon = EquilibriumParticle(
        mass=0.0,
        is_boson=True,
        temperature=1.0,
        dofs=2,
        mass0=ME,
        learn_temperature=True,
        net=em.net,
        condition_dim=1,
    )
    assert photon.net is em.net
    condition = torch.tensor([[-0.5], [0.5]])
    for p in (em, photon):
        p.set_logx(-1.0)
        p.prepare(condition)
    assert torch.equal(em.get_temperature(), photon.get_temperature())


def test_mass_conditioning_scales_every_species_and_is_inert_at_rho_zero():
    """m_phi(condition) = m_phi*10**(width*condition) with r held fixed, so condition=0 must reproduce the per-point
    run exactly and the width=0 path must not even see the condition channel."""
    width = 0.3
    p = BSMEMParticle(
        **_em_kwargs(),
        bsm_species=PHI_AP,
        condition_dim=1,
        net=_MLP_HEAD,
        condition_prior=ConditionPrior(mass=LogAxis(width)),
    )
    flat = BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP)
    condition = torch.tensor([[-1.0], [0.0], [1.0]])
    for q, r in ((p, condition), (flat, torch.zeros(3, 0))):
        q.set_logx(-1.0)
        q.prepare(r)
    assert p.bsm_mass_scale(condition).tolist() == pytest.approx([10.0**-width, 1.0, 10.0**width])
    assert flat.bsm_mass_scale(torch.zeros(3, 0)) == 1.0
    # condition=0 row: identical to the unconditional particle at the same (T, mass)
    rho_b, P_b = p.bsm_rho_P(flat.get_temperature(), flat.mass, p.bsm_mass_scale(condition))
    ref_b, refP_b = flat.bsm_rho_P(flat.get_temperature(), flat.mass)
    assert float(rho_b[1]) == float(ref_b[1]) and float(P_b[1]) == float(refP_b[1])
    # heavier phi -> less energy left in it at the same T
    assert float(rho_b[0]) > float(ref_b[1]) > float(rho_b[2])


def test_mass_conditioning_reaches_the_fit_quantity_per_row():
    """_rho_em is the T <-> rho_EM inversion's target; if the mass scale did not reach it, every
    control point would invert against the reference mass's EoS."""
    p = BSMEMParticle(
        **_em_kwargs(),
        bsm_species=PHI_AP,
        condition_dim=1,
        net=_MLP_HEAD,
        condition_prior=ConditionPrior(mass=LogAxis(0.3)),
    )
    p.set_logx(-1.0)
    condition = torch.tensor([[-1.0], [0.0], [1.0]])
    p.prepare(condition)
    g = p.fit_quantity(condition, torch.ones(3, 1))
    assert g[0] > g[1] > g[2]  # heavier phi/A' -> more energy in rho_EM at fixed T
    # the condition=0 row equals the unconditional fit quantity at the same state
    flat = BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP)
    flat.set_logx(-1.0)
    flat.prepare(torch.zeros(1, 0))
    assert float(g[1]) == pytest.approx(
        float(flat.fit_quantity(torch.zeros(1, 0), torch.ones(1, 1)))
    )


def test_prior_and_head_must_agree_on_the_channel_count():
    with pytest.raises(AssertionError, match="condition channel"):
        BSMEMParticle(
            **_em_kwargs(),
            bsm_species=PHI_AP,
            condition_prior=ConditionPrior(mass=LogAxis(0.3)),
        )


def test_per_point_flux_is_the_scalar_ratio_of_each_stratum():
    """The nu->EM flux under a discrete condition prior: one INDEPENDENT scalar ratio per control point,
    each exactly the validated ratio_flux of that stratum's rows."""
    torch.manual_seed(0)
    n, S = 400, 4
    support = torch.linspace(-0.8, 0.8, S)
    condition = support[torch.arange(n) % S].unsqueeze(-1)
    h, den = torch.rand(n) + 0.5, torch.rand(n) + 0.5
    true_flux = 0.7 - 0.4 * condition[:, 0]
    num = true_flux * den
    groups = _flux_groups(condition)
    got, se = NeffBathBase._ratio_flux(h, num, den, groups)
    assert torch.allclose(got, true_flux, rtol=1e-12)  # exactly representable per stratum
    assert se == pytest.approx(0.0, abs=1e-12)
    for s in support:  # each stratum IS the scalar estimator of its own rows
        m = condition[:, 0] == s
        ref, _ = NeffBathBase._ratio_flux(h[m], num[m], den[m])
        assert float(got[m][0]) == pytest.approx(float(ref), rel=1e-14)
    # unconditional (single control point) -> the plain scalar path
    assert _flux_groups(torch.zeros(n, 1)) is None
    assert _flux_groups(torch.zeros(n, 0)) is None


def test_a_continuous_prior_leaves_one_row_per_stratum():
    """A continuous draw is allowed -- it is the fully-independent-condition march -- but it degenerates
    the per-point ratio to one row, so the bath warns once instead of pretending it is a stratum."""
    n = 64
    inv, n_groups = _flux_groups(torch.rand(n, 2))
    assert n_groups == n and torch.equal(inv.sort().values, torch.arange(n))
    stub = SimpleNamespace(condition=torch.rand(n, 1), flux_min_rows=4, _flux_rows_warned=False)
    NeffBathBase._flux_groups(stub, stub)
    assert stub._flux_rows_warned is True  # and only once: the flag latches


# --- the r axis (2-D conditioning) ---------------------------------------------------------------

# baked at the centre of R_BOUNDS: the A' carries r(condition)/r_mid on top (bsm_r_factor)
R_BOUNDS = (2.01, 2.7)
R_MID = 0.5 * sum(R_BOUNDS)
PHI_AP_R = [
    {"dofs": 2, "mass": 10.0, "is_boson": True, "r_scaled": False},
    {"dofs": 3, "mass": R_MID * 10.0, "is_boson": True, "r_scaled": True},
]


_R_PRIOR = ConditionPrior(mass=LogAxis(0.3), r=LinearAxis(*R_BOUNDS))


def _r_particle(**kw):
    return BSMEMParticle(
        **_em_kwargs(),
        bsm_species=PHI_AP_R,
        condition_dim=2,
        net=_MLP_HEAD,
        condition_prior=_R_PRIOR,
        **kw,
    )


def test_r_factor_maps_rho_column_1_onto_the_bounds_and_is_inert_at_centre():
    p = _r_particle()
    condition = torch.tensor([[0.0, -1.0], [0.0, 0.0], [0.0, 1.0]])
    f = p.bsm_r_factor(condition)
    assert f.tolist() == pytest.approx([R_BOUNDS[0] / R_MID, 1.0, R_BOUNDS[1] / R_MID])
    # no r axis -> a plain 1.0, so the 1-D conditional and unconditional paths are untouched
    flat = BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP_R)
    assert flat.bsm_r_factor(torch.zeros(3, 2)) == 1.0


def test_r_conditioning_scales_only_the_ap():
    """The phi mass must not see r; the A' mass becomes r(condition)*m_phi. At the centre row the 2-D
    particle reproduces the fixed-r one exactly."""
    p = _r_particle()
    p.set_logx(-1.0)
    condition = torch.tensor([[0.0, -1.0], [0.0, 0.0], [0.0, 1.0]])
    p.prepare(condition)
    T, mass = p.get_temperature(), p.mass
    got = p.bsm_rho_P(T, mass, p.bsm_mass_scale(condition), p.bsm_r_factor(condition))[0]
    # heavier A' -> less energy left in it at the same T; phi contributes identically per row
    assert float(got[0]) > float(got[1]) > float(got[2])
    phi_only = boson_rho_P(T, mass * (10.0 / ME), 2.0, p._bsm_k)[0]
    ap = got - phi_only
    r_vals = torch.tensor([R_BOUNDS[0], R_MID, R_BOUNDS[1]])
    for i in range(3):
        expect = boson_rho_P(T[i], mass[i] * (r_vals[i] * 10.0 / ME), 3.0, p._bsm_k)[0]
        assert float(ap[i]) == pytest.approx(float(expect), rel=1e-12)
    flat = BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP_R)
    flat.set_logx(-1.0)
    flat.prepare(torch.zeros(1, 0))
    assert float(got[1]) == pytest.approx(float(flat.bsm_rho_P(T[1], mass[1])[0]), rel=1e-14)


def test_r_reaches_the_fit_quantity_per_row():
    p = _r_particle()
    p.set_logx(-1.0)
    condition = torch.tensor([[0.0, -1.0], [0.0, 0.0], [0.0, 1.0]])
    p.prepare(condition)
    g = p.fit_quantity(condition, torch.ones(3, 1))
    assert g[0] > g[1] > g[2]  # heavier A' -> more energy in rho_EM at fixed T


def test_bsm_reference_resolves_r():
    p = _r_particle()
    p.set_logx(-1.0)
    p.prepare(torch.zeros(1, 2))
    T, mass = p.get_temperature(), p.mass
    got = p.bsm_reference(scale=1.0, r=R_BOUNDS[1])(T, mass)[0]
    expect = p.bsm_rho_P(T, mass, 1.0, R_BOUNDS[1] / R_MID)[0]
    assert float(got) == float(expect)
    with pytest.raises(AssertionError, match="r condition axis"):
        BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP_R).bsm_reference(r=2.7)


def test_the_r_axis_needs_a_second_channel_and_an_r_scaled_species():
    with pytest.raises(AssertionError, match="condition channel"):
        BSMEMParticle(
            **_em_kwargs(),
            bsm_species=PHI_AP_R,
            condition_dim=1,
            net=_MLP_HEAD,
            condition_prior=_R_PRIOR,
        )
    with pytest.raises(AssertionError, match="r_scaled"):
        BSMEMParticle(
            **_em_kwargs(),
            bsm_species=PHI_AP,
            condition_dim=2,
            net=_MLP_HEAD,
            condition_prior=_R_PRIOR,
        )


def test_flux_groups_spend_the_batch_on_the_axes_it_can_afford():
    """A stratum is rows sharing the control point on every column the batch can AFFORD. A continuous
    r beside a discrete mass is dropped from the key, so the mass strata survive at full width and
    the flux carries a prior average over r; keeping it would shatter them to one row each. Both
    columns discrete gives the product grid."""
    torch.manual_seed(0)
    n, S = 400, 4
    support = torch.linspace(-0.8, 0.8, S)
    mass = support[torch.arange(n) % S]
    inv, n_groups = _flux_groups(torch.stack([mass, 2 * torch.rand(n) - 1], dim=-1), min_rows=4)
    assert n_groups == S  # r dropped: the mass strata keep all n/S rows
    assert torch.bincount(inv).tolist() == [n // S] * S
    # both columns discrete -> the product grid's strata, each with its own exact ratio
    r = torch.tensor([-1.0, 1.0])[torch.arange(n) // S % 2]
    inv, n_groups = _flux_groups(torch.stack([mass, r], dim=-1), min_rows=4)
    assert n_groups == 2 * S
    assert torch.bincount(inv).tolist() == [n // (2 * S)] * (2 * S)


# --- wiring -------------------------------------------------------------------------------------


def test_experiment_is_registered():
    import run
    from experiments.neff.experiment import NeffIIAExperiment

    assert run.EXPERIMENTS["neff_iia"] is NeffIIAExperiment
