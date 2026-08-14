"""The V8 two-state (nu_e, nu_x) mixing march (NEFF_MIXING_PLAN.md v8.1 (B)/(C), §0.15).

The bath layout is the SAME one the no-mixing Run C validated -- [e, nu_e, nu_x, photon] at dofs 2/4
-- with nu_x carrying the mu and tau flavour slots at f_mu = f_tau. That reduction is what makes the
flavour source non-stiff (the merged own-f rate is R_ex/2 <= 0.72*D against the pairwise mu-tau
slope's ~64*D), and non-stiffness is what lets the source leave the Patankar rate, which in turn is
what makes the committed exchange exactly zero-sum. This file pins that chain end to end:

* the degenerate limit reproduces the no-mixing operator SPECIES BY SPECIES -- the one test that
  checks the matrix kernels' internal flavour sums against the hand-derived (a_s, a_u)/flavour_weight
  mode counting of `NeffNoMixing`, which the three-diagonal A/B cannot see (it compares against a
  single n_flavours=3 self-interaction);
* the source is dof-weighted trace-free through the real bath;
* the BOOKS: what the sector commits equals what the EM sink is debited, up to the exchange alone;
* the meters the marginal Picard radius and the surviving grid channel are read on.
"""

import pytest
import torch

from experiments.neff import mixing as mx
from experiments.neff.bath import (
    NeutrinoCrossScattering,
    NeutrinoElectronAnnihilation,
    NeutrinoElectronScattering,
    NeutrinoFlavourAnnihilation,
    NeutrinoSelfInteraction,
)
from tests.experiments.neff_mixing_fixtures import GF, ME, NS, SIN2W
from tests.experiments.neff_mixing_fixtures import build2 as _build2
from tests.experiments.neff_mixing_fixtures import degenerate as _degenerate
from tests.experiments.neff_mixing_fixtures import heat as _heat

EM_IP, NU_E, NU_X = 0, 1, 2
GV, GA = -0.5 + 2.0 * SIN2W, -0.5
GE1, GE2 = GV + GA, GV**2 + GA**2
C_ALPHA = {NU_E: GE2 + 2.0 * (1.0 + GE1), NU_X: GE2}  # nu_e is CC-enhanced, nu_x is NC-only
DELTA = {NU_E: 1.0, NU_X: 0.0}


@pytest.fixture(autouse=True)
def dtype64():
    torch.set_default_dtype(torch.float64)
    yield


# --- layout ---------------------------------------------------------------------------------------


def test_the_layout_is_the_validated_no_mixing_one_with_a_flavour_slot_map():
    bath, parts, sp, _ = _build2()
    assert len(parts) == 4  # [e, nu_e, nu_x, photon] -- no third diagonal
    assert [int(p.dofs) for p in sp] == [2, 4]
    assert bath.closure.species_ips == [NU_E, NU_X]
    assert bath.closure.slots == ((0,), (1, 2))  # nu_x carries mu AND tau
    assert bath.closure.bath_ips == [NU_E, NU_X, NU_X]
    assert bath.closure.index_of(NU_X) == (1, 2)
    assert bath.closure.species_index(NU_X) == 1
    assert [len(bath.process_list_by_particle[ip]) for ip in (NU_E, NU_X)] == [4, 4]
    assert all(p.flavour == bath.closure.index_of(p.idxs_in[0]) for p in bath.process_list)


def test_a_mismatched_dof_count_is_refused():
    with pytest.raises(AssertionError, match="flavour slots"):
        _build2(dofs=[2, 2])  # 2 slots, not 3


def test_the_merged_species_reads_one_occupancy_into_two_flavour_slots():
    bath, _, sp, y = _build2()
    _degenerate(sp)
    _heat(sp[1], 0.05)
    f = bath.closure.occupancies(y)
    assert f.shape == (NS, 3)
    assert torch.equal(f[:, 1], f[:, 2])  # f_mu == f_tau, by construction
    assert not torch.equal(f[:, 0], f[:, 1])
    assert torch.equal(bath.closure.species_f(f), torch.stack([f[:, 0], f[:, 1]], dim=-1))
    # ...so the mu-tau coherence is identically zero and never reaches the kernels or the PSD guard
    real, imag = mx.attractor(bath.closure.h_eff_over_hubble(y), f)
    assert float(real[:, 1, 2].abs().max()) == 0.0 and float(imag[:, 1, 2].abs().max()) == 0.0


def test_rho_nu_is_per_flavour_not_per_species():
    """eq. 101's rho_nu is a PER-FLAVOUR moment while `get_energy_density` carries the dofs, so the
    merged species must be divided by the flavours it holds -- else its H_eff entries, and with them
    the splittings the whole closure turns on, come out scaled by that count."""
    bath, _, sp, _ = _build2()
    _degenerate(sp)  # equal occupancies: every flavour must give the SAME rho_nu entry
    rho = bath.closure.rho_nu()
    assert torch.equal(rho, torch.diag(rho.diagonal()))
    d = rho.diagonal()
    assert float(d[1]) == pytest.approx(float(d[0]), rel=1e-12)
    assert float(d[2]) == pytest.approx(float(d[0]), rel=1e-12)
    assert float(d[1]) == pytest.approx(0.5 * float(sp[1].get_energy_density().mean()), rel=1e-14)


# --- T-V8a: the degenerate limit, against the validated no-mixing operator -------------------------


def _fixed_draw(proc, y1, nsamples=8, seed=17):
    torch.manual_seed(seed)
    p, det = proc.sample_phase_space(nsamples, y1=y1, for_training=False)
    return lambda *a, **kw: (p, det)


def _integrand(proc, y1, draw):
    proc.sample_phase_space = draw
    proc.collision_contribution(0, y1=y1, breakdown=False, for_training=False, with_kappa=False)
    return proc.results["integrand"]


@pytest.mark.parametrize("nu", [NU_E, NU_X])
def test_the_two_state_bath_reproduces_the_no_mixing_operator_at_degenerate_flavours(nu):
    """T-V8a. At dF = 0 the closure's off-diagonals vanish, so the matrix operator must collapse onto
    the scalar one -- and this layout makes that a SPECIES-level statement. The mixing side gets its
    mode counting from 3x3 matrix traces; the scalar side from hand-derived (a_s, a_u) and
    flavour_weight constants that split the same physics into self / cross-scattering /
    flavour-changing annihilation. Nothing else checks those two derivations against each other."""
    bath, parts, sp, y = _build2(processes="all")
    _degenerate(sp)
    y1 = y.reshape(-1, 1)
    kw = {"particles": parts, "me": ME, "GF": GF, "sin2w": SIN2W}
    other = NU_X if nu == NU_E else NU_E
    # per-species mode sums (the weight table at NeffNoMixing.__init__): nu_e sees 1 own flavour and
    # {mu, tau} = 2 partners; nu_x sees 2 own flavours and {e} = 1 partner
    n_own, w = (1, 2.0) if nu == NU_E else (2, 1.0)
    nunu = [
        NeutrinoSelfInteraction(idxs_in=(nu, nu), idxs_out=(nu, nu), n_flavours=n_own, **kw),
        NeutrinoCrossScattering(idxs_in=(nu, other), idxs_out=(nu, other), flavour_weight=w, **kw),
        NeutrinoFlavourAnnihilation(
            idxs_in=(nu, nu), idxs_out=(other, other), flavour_weight=w, **kw
        ),
    ]
    procs = bath.process_list_by_particle[nu]  # [self, pair, e-scattering, annihilation]
    pairs = [
        (procs[:2], nunu),  # the nu-nu sector: matrix self+pair vs the three scalar channels
        (
            [procs[2]],
            [
                NeutrinoElectronScattering(
                    idxs_in=(nu, EM_IP),
                    idxs_out=(nu, EM_IP),
                    C_alpha=C_ALPHA[nu],
                    delta=DELTA[nu],
                    **kw,
                )
            ],
        ),
        (
            [procs[3]],
            [
                NeutrinoElectronAnnihilation(
                    idxs_in=(nu, nu), idxs_out=(EM_IP, EM_IP), delta=DELTA[nu], **kw
                )
            ],
        ),
    ]
    for mixing_procs, scalars in pairs:
        draw = _fixed_draw(mixing_procs[0], y1, seed=53 + nu)
        got = sum(_integrand(p, y1, draw) for p in mixing_procs)
        want = sum(_integrand(p, y1, draw) for p in scalars)
        assert float(want.abs().max()) > 0.0  # a null comparison would pass vacuously
        assert torch.allclose(got, want, rtol=1e-11, atol=1e-14 * float(want.abs().max())), (
            f"nu={nu} {[type(p).__name__ for p in scalars]}: "
            f"max rel {float(((got - want).abs() / want.abs().clamp(min=1e-300)).max()):.3e}"
        )


# --- T-V8b: the source is dof-weighted trace-free through the bath --------------------------------


def test_the_source_is_dof_weighted_trace_free_through_the_bath():
    """T-V8b. `2*S_e + 4*S_x == 0` pointwise: the merged march conserves neutrino energy and number
    across the dof split BY CONSTRUCTION (the dof-weighted column sums of the reduced generator),
    not by cancellation of large terms."""
    bath, _, sp, y = _build2()
    _degenerate(sp)
    _heat(sp[1], 0.05)
    kappa = torch.rand(NS, mx.N_COMPONENTS) * 2.0
    S, slope = bath.closure.osc_source_at(y, kappa)
    assert S.shape == (NS, 2) and slope.shape == (NS, 2)
    assert float(S.abs().max()) > 0.0
    dofs = torch.tensor([float(p.dofs) for p in sp])
    assert float((dofs * S).sum(-1).abs().max()) < 1e-13 * float(S.abs().max())
    # the two-state closed form: S_e = -R(f_e - f_x), S_x = +R/2 (f_e - f_x), so S_e = -2 S_x exactly
    assert torch.allclose(S[:, 0], -2.0 * S[:, 1], rtol=1e-12, atol=1e-300)
    assert bool((slope >= 0.0).all())
    assert torch.allclose(slope[:, 1], 0.5 * slope[:, 0], rtol=1e-12, atol=1e-300)


def test_degenerate_flavours_give_no_source():
    """The source is spelled on the flavour DIFFERENCES (`generator_source`), so degenerate flavours
    are a structural zero rather than a cancellation of W entries that run to ~1e3. What is left is
    the 1-ulp disagreement between two separate evaluations of the same fitted state."""
    bath, _, sp, y = _build2()
    _degenerate(sp)
    term = bath.get_collision_step_term(y, nsamples=32, ip=NU_E)
    osc, step = bath._osc_step[NU_E], term.step_term
    assert float(osc.abs().max()) <= 1e-14 * float(step.abs().max())
    assert bool(torch.isfinite(step).all())


# --- T-V8c2: the BOOKS -----------------------------------------------------------------------------


def _books(bath, y, eps, nsamples=32):  # TOTAL over the 4 mixing carriers, i.e. 8 each
    """Run one imposed-lag step through both books.

    Returns the sector's COMMITTED flux, the flux the EM sink is DEBITED, the exchange's own energy
    moment, the flux the sink SHOULD get (the live collision term limited by the collision rate
    alone), and a lag-independent normalising scale.
    """
    committed = debited = exchange = want = scale = 0.0
    for ip in bath.closure.species_ips:
        dg = eps * (1.0 + torch.arange(NS, dtype=y.dtype))  # a COMMON-mode lag
        term = bath.get_collision_step_term(y, nsamples=nsamples, ip=ip)
        osc = bath._osc_step[ip]
        _, D9 = bath._mixing_D[ip]
        d_coll = torch.stack([D9[:, a] for a in bath.closure.index_of(ip)], dim=-1).mean(-1)
        s_eff = term.step_term - term.kappa * dg  # what stepper._push_committed_flux hands back
        bath.set_committed_step_term(ip, y, s_eff)
        committed += bath._nu_flux_of(ip, y, s_eff)[0]
        debited += bath._coll_flux[ip]
        exchange += bath._osc_flux[ip]
        want += bath._nu_flux_of(ip, y, term.step_term - osc - d_coll * dg)[0]
        scale += abs(bath._nu_flux_of(ip, y, term.step_term - osc)[0])
    return committed, debited, exchange, want, scale


@pytest.mark.parametrize("osc_implicit", [0.0, 1.0])
@pytest.mark.parametrize("eps", [0.0, 1e-2])
def test_the_sink_is_debited_the_committed_collision_flux(eps, osc_implicit):
    """Half of T-V8c2: whatever the Patankar rate is, the sink must be debited the live collision
    term limited by the COLLISION rate alone. `osc_implicit` undoes its own share of the limiter to
    keep this true, so this half holds for both spellings -- it is the PHYSICS half."""
    bath, _, sp, y = _build2(em_coupling=True, osc_implicit=osc_implicit)
    _degenerate(sp)
    _heat(sp[1], 0.05)
    _, debited, _, want, scale = _books(bath, y, eps)
    assert abs(debited - want) <= 1e-10 * scale


@pytest.mark.parametrize("eps", [0.0, 1e-2])
def test_the_books_close_up_to_the_exchange_alone(eps):
    """The other half of T-V8c2, and the direct regression for the -2.4e-3 leak (§0.13 a). What the
    nu sector COMMITS minus what the sink is DEBITED must be the exchange's own energy moment and
    NOTHING else -- at any imposed lag. Together with the test above this forces `kappa = D_coll`:
    the sink cannot simultaneously be debited the physical collision flux AND balance the books
    unless the exchange is entirely outside the per-species Patankar rate.

    What survives is the grid channel: the exchange is zero-sum pointwise but each species estimates
    its share on its own outer draw, so `exchange` itself is not zero. That is MC noise, not a drain."""
    bath, _, sp, y = _build2(em_coupling=True)
    _degenerate(sp)
    _heat(sp[1], 0.05)
    committed, debited, exchange, _, scale = _books(bath, y, eps)
    assert abs((committed - debited) - exchange) <= 1e-10 * scale


def test_osc_implicit_reinstates_the_lag_channel_and_scales_with_it():
    """The fallback lever, measured: folding the exchange back into the Patankar rate opens the lag
    channel again -- linearly in the lag AND in `osc_implicit`, exactly as §0.13 (d) measured for the
    V6 spelling. That is the energy price of the Picard robustness it buys, and why 0 is the default."""
    leak = {}
    for imp in (0.0, 0.5, 1.0):
        bath, _, sp, y = _build2(em_coupling=True, seed=5, osc_implicit=imp)
        _degenerate(sp)
        _heat(sp[1], 0.05)
        for eps in (0.0, 1e-2):
            torch.manual_seed(3)  # the SAME draws in every arm: only the lag and the lever differ
            committed, debited, exchange, _, scale = _books(bath, y, eps)
            leak[imp, eps] = ((committed - debited) - exchange) / scale
    for imp in (0.0, 0.5, 1.0):
        assert abs(leak[imp, 0.0]) <= 1e-12  # no lag, no leak, whatever the lever
    assert abs(leak[0.0, 1e-2]) <= 1e-12  # C-explicit: no lag channel at all
    assert abs(leak[1.0, 1e-2]) > 1e-6  # V6 spelling: the leak is back
    assert leak[0.5, 1e-2] == pytest.approx(0.5 * leak[1.0, 1e-2], rel=1e-6)


# --- T-V8d / T-V8e': the meters --------------------------------------------------------------------


def test_the_psd_guard_stops_being_load_bearing():
    """T-V8d. The mu-tau pair is the one that sits at |h/Delta| ~ 5.7 forever and drove `psd_clamped`
    to 1-5% of steps; with f_mu = f_tau its coherence is identically zero, so nothing is clamped and
    the guard becomes a real assertion. The RAW `max_h_over_delta` still reads ~5.7 -- it is a
    property of H_eff alone, independent of f -- so the honest meter is the dF-weighted one."""
    bath, _, sp, y = _build2()
    _degenerate(sp)
    _heat(sp[1], 0.05)
    out = bath.mixing_diagnostics(y)
    assert out["psd_clamped"] == 0.0
    assert out["psd_violation"] == 0.0
    assert out["h_over_delta_weighted"] <= 0.23
    assert out["max_h_over_delta"] > 5.0  # unchanged, and not a defect
    assert out["min_eig_F"] >= -1e-12 and out["max_eig_F"] <= 1.0 + 1e-12


def test_the_picard_radius_meter_bounds_the_explicit_sources_contraction():
    """T-V8e'. With the exchange explicit, one Picard sweep is a Jacobi iteration on the reduced
    generator and `osc_picard_rho` is the h-free bound on its radius: below 1 the sweep contracts at
    EVERY step size. It is the guard for the one regime where C-explicit is marginal -- R_ex/D
    saturates at 1.4275 once the vacuum term dominates H_eff, which would put the bound at 1.5*1.4275
    if h*kappa were unbounded there (it is not; §0.15)."""
    bath, _, sp, y = _build2()
    _degenerate(sp)
    _heat(sp[1], 0.05)
    bath.get_collision_step_term(y, nsamples=48, ip=NU_E)
    out = bath.mixing_diagnostics(y)
    rho, rho_max = out["osc_picard_rho"], out["osc_picard_rho_max"]
    assert 0.0 < rho <= rho_max < 1.5 * 1.4275 + 1e-6
    # folding the own-species rate into kappa leaves only the cross terms lagged, which is strictly
    # more contractive -- the fallback's whole point
    im, _, sp_i, y_i = _build2(osc_implicit=1.0)
    _degenerate(sp_i)
    _heat(sp_i[1], 0.05)
    im.get_collision_step_term(y_i, nsamples=48, ip=NU_E)
    im_out = im.mixing_diagnostics(y_i)
    assert im_out["osc_picard_rho"] < rho
    assert im_out["osc_picard_rho_max"] < 0.59  # the two-state off-diagonal bound

    null, _, sp0, y0 = _build2(osc_scale=0.0)
    _degenerate(sp0)
    null.get_collision_step_term(y0, nsamples=48, ip=NU_E)
    assert null.mixing_diagnostics(y0)["osc_picard_rho"] == 0.0


def test_the_trace_meter_reads_the_surviving_grid_channel():
    """`osc_trace_E`: the exchange is zero-sum pointwise, but each species estimates its share on its
    own outer draw with its own MC damping, so the dof-weighted sum of the energy moments is not.
    That residual is what a shared nu-sector draw would remove."""
    bath, _, sp, y = _build2(em_coupling=True)
    _degenerate(sp)
    assert "osc_trace_E" not in bath.mixing_diagnostics(y)  # nothing committed yet
    _heat(sp[1], 0.05)
    scale = _books(bath, y, 0.0)[-1]
    trace = bath.mixing_diagnostics(y)["osc_trace_E"]
    # MC residual, not a drain: small RELATIVE to the flux it is a residual of
    assert trace != 0.0 and abs(trace) < 1e-2 * scale
    # degenerate flavours: no exchange at all, so the channel is exactly zero
    n, _, sp0, y0 = _build2(em_coupling=True)
    _degenerate(sp0)
    _books(n, y0, 0.0)
    assert abs(n.mixing_diagnostics(y0)["osc_trace_E"]) < 1e-15


def test_diagnostic_eval_restores_the_new_caches():
    bath, _, sp, y = _build2(em_coupling=True)
    _degenerate(sp)
    _heat(sp[1], 0.05)
    _books(bath, y, 0.0)
    saved = (dict(bath._osc_flux), dict(bath._coll_flux))
    with bath.diagnostic_eval():
        bath.get_collision_step_term(y, nsamples=32, ip=NU_E)
        bath.set_committed_step_term(NU_E, y, bath._osc_step[NU_E] * 0.0 + 1.0)
    assert bath._osc_flux == saved[0] and bath._coll_flux == saved[1]
