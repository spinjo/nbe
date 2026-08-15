"""Bath-level wiring of the V6 mixing path: the per-diagonal standard step term, the H_eff/rho_nu
construction, the oscillation source and its exact trace cancellation, the osc_scale=0 null and the
EM flux (which must see the COLLISION flux only).
"""

import math

import pytest
import torch

from beans.madnis import ArmedStash
from experiments.neff import mixing as mx
from tests.beans.test_madnis_sampling import MADNIS_CFG
from tests.experiments.neff_mixing_fixtures import NDIAG, NS
from tests.experiments.neff_mixing_fixtures import build as _build
from tests.experiments.neff_mixing_fixtures import degenerate as _degenerate
from tests.experiments.neff_mixing_fixtures import heat as _heat


@pytest.fixture(autouse=True)
def dtype64():
    torch.set_default_dtype(torch.float64)
    yield


# --- layout ---------------------------------------------------------------------------------------


def test_bath_layout_is_the_plain_five_particle_one():
    bath, parts, diag, _ = _build()
    assert len(parts) == 2 + NDIAG
    assert bath.closure.bath_ips == [1, 2, 3]
    assert bath.closure.particles == diag
    assert bath.photon is parts[-1]
    assert bath._nu_ips == [1, 2, 3]  # standard per-species EM flux path
    assert bath.flux_keys == [1, 2, 3]
    assert not hasattr(bath, "sector")


def test_every_diagonal_gets_its_own_process_list():
    bath, _, _, _ = _build(processes="all")
    for ip in bath.closure.species_ips:
        procs = bath.process_list_by_particle[ip]
        assert len(procs) == 4  # self, pair, e-scattering, annihilation
        assert all(p.idxs_in[0] == ip for p in procs)  # observed leg == this species
        assert all(p.flavour == (ip - 1,) for p in procs)  # one flavour slot each, here
    assert len(bath.process_list) == 4 * NDIAG


# --- H_eff / the closure --------------------------------------------------------------------------


def test_h_eff_is_real_symmetric_and_deeply_adiabatic():
    bath, _, _, y = _build()
    H = bath.closure.h_eff_over_hubble(y)
    assert torch.equal(
        H, H.transpose(-1, -2)
    )  # symmetrized exactly: osc_source's trace rests on it
    assert not H.is_complex()
    # §4.4: the mu-tau pair's small diagonal splitting is offset by the LARGEST off-diagonal entry,
    # so the eigenvalue gap never closes -- alarm threshold is gap/H ~ 30
    assert float(mx.h_eff_gap(H).min()) > 100.0


def test_rho_nu_is_diagonal_and_tracks_the_marched_species():
    bath, _, diag, _ = _build()
    rho_nu = bath.closure.rho_nu()
    assert torch.equal(rho_nu, torch.diag(rho_nu.diagonal()))
    for a, p in enumerate(diag):
        assert float(rho_nu[a, a]) == pytest.approx(float(p.get_energy_density().mean()), rel=1e-14)


def test_degenerate_flavours_have_no_off_diagonals_but_a_distortion_creates_them():
    bath, _, diag, y = _build()
    _degenerate(diag)  # what the shared pretrain leaves at x0: identical flavours, dF = 0
    real, imag = bath.closure.matrices(y)
    off = ~torch.eye(3, dtype=torch.bool).expand_as(real)
    assert float(real[off].abs().max()) == 0.0 and float(imag.abs().max()) == 0.0
    _heat(diag[1], 0.05)
    real, _ = bath.closure.matrices(y)
    assert float(real[off].abs().max()) > 0.0


def test_kernel_offdiag_switch_controls_what_the_kernels_see():
    bath, _, diag, y = _build(kernel_offdiag=False)
    _degenerate(diag)
    _heat(diag[1], 0.05)
    real, imag = bath.closure.matrices(y)
    off = ~torch.eye(3, dtype=torch.bool).expand_as(real)
    assert float(real[off].abs().max()) == 0.0 and float(imag.abs().max()) == 0.0


# --- the step term ---------------------------------------------------------------------------------


def test_step_term_shapes_and_the_own_component_kappa():
    bath, _, _, y = _build()
    for ip in bath.closure.bath_ips:
        term = bath.get_collision_step_term(y, nsamples=32, ip=ip)
        assert term.step_term.shape == (NS,) and term.std.shape == (NS,)
        assert term.kappa.shape == (NS,) and bool((term.kappa >= 0).all())
        assert bool(torch.isfinite(term.step_term).all())


def test_the_oscillation_source_sums_to_zero_across_the_three_diagonals():
    bath, _, diag, y = _build()
    _degenerate(diag)
    _heat(diag[1], 0.05)
    _heat(diag[2], 0.02)
    kappa = torch.rand(NS, mx.N_COMPONENTS) * 2.0
    S, slope = bath.closure.osc_source_at(y, kappa)
    assert S.shape == (NS, NDIAG) and slope.shape == (NS, NDIAG)
    assert float(S.abs().max()) > 0.0
    assert float(S.sum(-1).abs().max()) < 1e-14 * float(S.abs().max())
    # the slope is the source's own-f damping: positive, and NOT trace-free (§0.7 F-S2)
    assert bool((slope >= 0.0).all()) and float(slope.max()) > 0.0
    assert float(slope.sum(-1).min()) > 0.0


def test_oscillation_adds_exactly_the_source_to_the_same_collision_term():
    # with the kernels kept diagonal, osc_scale is the ONLY difference between the two runs, so the
    # step terms must differ by exactly the source and the collision channel must be bit-identical
    steps, oscs, y_ref = {}, {}, None
    for osc in (0.0, 1.0):
        bath, _, diag, y = _build(osc_scale=osc, seed=1, kernel_offdiag=False)
        _degenerate(diag)
        _heat(diag[1], 0.05)  # a real flavour distortion, so osc_scale=1 genuinely differs
        y_ref = y if y_ref is None else y_ref
        torch.manual_seed(11)
        steps[osc] = bath.get_collision_step_term(y_ref, nsamples=32, ip=1)
        oscs[osc] = bath._osc_step[1]
    assert float(oscs[0.0].abs().max()) == 0.0
    assert float(oscs[1.0].abs().max()) > 0.0
    assert torch.equal(steps[0.0].c_over_h, steps[1.0].c_over_h)
    assert torch.allclose(
        steps[1.0].step_term - steps[0.0].step_term, oscs[1.0], rtol=1e-12, atol=1e-300
    )
    # ...and the Patankar rate is UNCHANGED by osc_scale: the flavour source is explicit, which is
    # what keeps the committed exchange zero-sum (v8.1 (C); the test below is the direct statement)
    assert torch.equal(steps[1.0].kappa, steps[0.0].kappa)


def test_the_patankar_rate_excludes_the_flavour_source_by_default():
    """v8.1 (C): `kappa = D_coll` is the only per-species scalar rate for which the committed flux
    `s_eff = live - kappa*dg` leaves the exchange zero-sum, so it is the only one whose books close
    with the physically correct collision flux (§0.13 g). `osc_implicit` restores the V6 spelling."""
    bath, _, diag, y = _build()
    _degenerate(diag)
    _heat(diag[1], 0.05)
    ip = 2
    term = bath.get_collision_step_term(y, nsamples=64, ip=ip)
    y_D, D9 = bath._mixing_D[ip]
    (a,) = bath.closure.index_of(ip)
    assert torch.equal(term.kappa, D9[:, a])  # the collision damping, and nothing else
    assert ip not in bath._osc_frac and ip not in bath._live_step  # no limiter to undo

    im, _, diag_i, y_i = _build(osc_implicit=1.0)
    _degenerate(diag_i)
    _heat(diag_i[1], 0.05)
    t_i = im.get_collision_step_term(y_i, nsamples=64, ip=ip)
    y_Di, D9i = im._mixing_D[ip]
    _, slope = im.closure.osc_source_at(y_Di, D9i)
    i = im.closure.species_index(ip)
    assert torch.allclose(t_i.kappa, D9i[:, a] + slope[:, i], rtol=1e-14, atol=0.0)
    assert bool((t_i.kappa > D9i[:, a]).all())


def test_the_kernel_offdiag_lever_moves_the_step_term_at_second_order():
    """§0.7 F-S3: the closure's F*_ab reaches C_aa only through K_ab F_ba, so `kernel_offdiag` is an
    O(|F*|^2) lever. T-R1 runs at DEGENERATE flavours where F* == 0, so this is the only test that
    exercises the off-diagonal path through the real process objects."""
    steps, offs = {}, {}
    for flag in (False, True):
        bath, _, diag, y = _build(kernel_offdiag=flag, seed=5)
        _degenerate(diag)
        _heat(diag[1], 0.4)  # a LARGE distortion, so the second-order effect is above MC noise
        torch.manual_seed(23)
        steps[flag] = bath.get_collision_step_term(y, nsamples=64, ip=1).step_term
        f = bath.closure.occupancies(y)
        R, _ = bath.closure.matrices(y)
        offs[flag] = float((R - torch.diag_embed(f)).abs().max() / f.abs().max())
    assert offs[True] > 0.0 and offs[False] == 0.0
    rel = float((steps[True] - steps[False]).abs().max() / steps[False].abs().max())
    assert rel > 0.0  # the lever does something...
    assert rel < offs[True] ** 2  # ...and it is second order: a first-order effect would be ~off


def test_the_breakdown_reports_a_real_gain_loss_split():
    # §0.7 F-S6: a matrix state has no scalar gain/loss, but the two anticommutator halves are the
    # observed diagonal's gain and loss rates -- the eval page used to get a zeroed loss channel.
    bath, _, diag, y = _build()
    _degenerate(diag)
    _heat(diag[1], 0.05)
    proc = bath.process_list_by_particle[1][2]  # the nu-e elastic term
    torch.manual_seed(29)
    proc.collision_contribution(16, y1=y.reshape(-1, 1), breakdown=True, for_training=False)
    r = proc.results
    assert torch.allclose(r["integrand_pls"] - r["integrand_mns"], r["integrand"], rtol=1e-12)
    assert float(r["integrand_mns"].abs().max()) > 0.0  # not the old zeroed channel
    assert bool((r["integrand_pls"] >= 0.0).all()) and bool((r["integrand_mns"] >= 0.0).all())


def test_the_madnis_training_stash_is_left_consumable():
    # §0.7 F-S5: FlowTrainer.step consumes a TrainStash; the sampler arms an ArmedStash that every
    # collision_contribution override has to finish. One flow, no trainer (training disabled), so
    # the draw arms nothing itself and the hand-made stash is the only thing under test.
    bath, _, diag, y = _build()
    proc = bath.process_list_by_particle[1][0]
    proc._init_madnis(torch.device("cpu"), MADNIS_CFG)
    y1 = y.reshape(-1, 1)
    proc.madnis.stash = ArmedStash(  # full-grid stash: finish_stash resamples from it
        torch.zeros(NS * 8, proc.madnis.dim),
        torch.zeros(NS * 8),
        torch.zeros(NS * 8, proc.madnis.condition.dim),
        (NS, 8),
        torch.ones(NS),  # deliverable row weights (uniform here: only the contract is under test)
    )
    torch.manual_seed(31)
    proc.collision_contribution(8, y1=y1, breakdown=False, for_training=True)
    # the override called finish_stash: the armed stash was consumed (no trainer here, so there is
    # no minibatch to resample -- an ArmedStash left behind would raise in madnis.training_step)
    assert not isinstance(proc.madnis.stash, ArmedStash)


def test_no_oscillation_source_when_the_flavours_are_degenerate():
    bath, _, diag, y = _build()
    _degenerate(diag)
    term = bath.get_collision_step_term(y, nsamples=32, ip=1)
    assert float(bath._osc_step[1].abs().max()) == 0.0
    assert bool(torch.isfinite(term.step_term).all())


# --- the EM sink -----------------------------------------------------------------------------------


def test_em_sink_sees_the_collision_flux_only():
    # the oscillation moves zero NET neutrino energy analytically, so each species' flux drops its
    # own source before the ratio estimator (§v6.1 step 3) -- otherwise the sum would not cancel
    bath, _, diag, y = _build(em_coupling=True)
    _degenerate(diag)
    _heat(diag[1], 0.05)
    term = bath.get_collision_step_term(y, nsamples=32, ip=1)
    assert float(bath._osc_step[1].abs().max()) > 0.0
    coll = term.step_term - bath._osc_step[1]
    assert bath._nu_flux[1] == pytest.approx(bath._nu_flux_of(1, y, coll), rel=1e-12)
    assert bath._nu_flux[1] != pytest.approx(bath._nu_flux_of(1, y, term.step_term), rel=1e-6)


@pytest.mark.parametrize("osc_implicit", [0.0, 1.0])
def test_committed_push_updates_the_em_sink_and_still_drops_the_source(osc_implicit):
    bath, _, diag, y = _build(em_coupling=True, osc_implicit=osc_implicit)
    _degenerate(diag)
    _heat(diag[1], 0.05)
    term = bath.get_collision_step_term(y, nsamples=32, ip=1)
    osc = bath._osc_step[1]
    coll = term.step_term - osc
    s_eff = 0.5 * coll + osc  # a limited step: dg != 0
    bath.set_committed_step_term(1, y, s_eff)
    want = s_eff - osc
    if osc_implicit:  # the oscillation's share of the limiter has to come back
        want = want + bath._osc_frac[1] * (term.step_term - s_eff)
    assert bath._nu_flux[1] == pytest.approx(bath._nu_flux_of(1, y, want), rel=1e-12)


def test_the_committed_flux_pairs_with_the_LATEST_iterate():
    # the stepper hands back s_eff = live_step - kappa*(g_target - g_live) with S outside the
    # Patankar rate, so s_eff - S is exactly the committed collision flux -- provided the cached S is
    # the one that produced THAT s_eff. A Picard sequence (and an interleaved diagnostic redraw)
    # must therefore leave the last live iterate's cache in place.
    bath, _, diag, y = _build(em_coupling=True)
    _degenerate(diag)
    _heat(diag[1], 0.05)
    bath.get_collision_step_term(y, nsamples=16, ip=1)
    osc1 = bath._osc_step[1].clone()
    with bath.diagnostic_eval():  # a diagnostic draw must not become the committed pairing
        bath.get_collision_step_term(y, nsamples=8, ip=1)
    assert torch.equal(bath._osc_step[1], osc1)
    term2 = bath.get_collision_step_term(y, nsamples=48, ip=1)
    osc2 = bath._osc_step[1].clone()
    assert not torch.equal(osc1, osc2)  # a fresh draw means a fresh D, hence a fresh S
    dg = 1e-3 * torch.arange(1.0, NS + 1.0)
    s_eff = term2.step_term - term2.kappa * dg  # the stepper's committed flux
    y_D, D = bath._mixing_D[1]
    kap_coll = D[:, 0]  # the COLLISION damping alone; term2.kappa also carries the source's slope
    bath.set_committed_step_term(1, y, s_eff)
    # what the sink must end up with: the collision flux at the committed state, i.e. the live
    # collision term limited by the COLLISION rate only -- the oscillation's share of the limiter
    # belongs to a channel that moves zero net neutrino energy.
    want = term2.step_term - osc2 - kap_coll * dg
    assert bath._nu_flux[1] == pytest.approx(bath._nu_flux_of(1, y, want), rel=1e-10)
    assert bath._nu_flux[1] != pytest.approx(bath._nu_flux_of(1, y, s_eff - osc1), rel=1e-12)


def test_diagnostic_eval_restores_the_source_cache():
    bath, _, diag, y = _build(em_coupling=True)
    _degenerate(diag)
    _heat(diag[1], 0.05)
    bath.get_collision_step_term(y, nsamples=32, ip=1)
    saved = bath._osc_step[1].clone()
    with bath.diagnostic_eval():
        bath.get_collision_step_term(y, nsamples=8, ip=1)
    assert torch.equal(bath._osc_step[1], saved)


# --- telemetry --------------------------------------------------------------------------------------


def test_mixing_diagnostics_reports_the_closure_meters():
    bath, _, diag, y = _build()
    _degenerate(diag)
    _heat(diag[1], 0.05)
    d = bath.mixing_diagnostics(y)
    assert set(d) == {
        "gap_over_H",
        "psd_violation",
        "psd_violation_obs",
        "psd_clamped",
        "min_eig_F",
        "max_eig_F",
        "max_offdiag",
        "max_h_over_delta",
        "h_over_delta_weighted",
    }
    assert d["gap_over_H"] > 100.0
    assert 0.0 <= d["psd_clamped"] <= 1.0 and d["psd_violation"] >= 0.0
    assert 0.0 <= d["psd_violation_obs"] <= d["psd_violation"]
    assert d["max_offdiag"] > 0.0
    assert d["max_h_over_delta"] > 0.0  # the closure's expansion parameter (§0.5 F-R3)
    # the raw max is the always-on mu-tau constant; the WEIGHTED one scales each pair by its share
    # of the largest dF, and is what the alarm is thresholded on (§0.7 F-S1)
    assert d["h_over_delta_weighted"] <= d["max_h_over_delta"]
    assert (
        d["min_eig_F"] >= -1e-12 and d["max_eig_F"] <= 1.0 + 1e-12
    )  # psd_clamp delivers a density matrix
    with_kappa = bath.mixing_diagnostics(y, nsamples=16)
    assert with_kappa["max_D_over_gap"] < 1.0  # the Delta >> D margin the kernel closure rests on


def test_the_damping_margin_is_reported_from_the_live_step_term_without_a_redraw():
    # F-R3/F-R2: the meter the kernel closure rests on must exist on the TELEMETRY path, which calls
    # mixing_diagnostics at nsamples=0 -- so the step term's own nine dampings have to carry it
    bath, _, diag, y = _build()
    _degenerate(diag)
    _heat(diag[1], 0.05)
    assert "max_D_over_gap" not in bath.mixing_diagnostics(y)  # nothing marched yet
    bath.get_collision_step_term(y, nsamples=32, ip=1)
    y_D, D = bath._mixing_D[1]
    assert D.shape == (NS, mx.N_COMPONENTS) and torch.equal(y_D, y)
    d = bath.mixing_diagnostics(y)
    assert d["max_D_over_gap"] == pytest.approx(bath.closure.damping_margin(y_D, D), rel=1e-14)
    assert 0.0 <= d["max_D_over_gap"] < 1.0


def test_h_eff_over_hubble_does_not_couple_its_y_to_the_prepared_batch():
    # F-R4: H_eff/H used to divide by a (B, 1..., 1, 1)-shaped Hubble, so `y` had to line up with
    # the PREPARED batch. It is one scalar rate per step, and now enters as one. (The OCCUPANCIES
    # still obey the particle rule -- B == 1 or B == len(y) -- which is why the telemetry grid is
    # read after the march loop re-prepares at B=1; see the diagnostics docstring.)
    bath, parts, diag, y = _build()  # prepared at B = NS
    _degenerate(diag)
    _heat(diag[1], 0.05)
    grid = torch.linspace(0.2, 8.0, 13)
    assert bath.closure.h_eff_over_hubble(grid).shape == (13, 3, 3)  # len != NS: used to raise
    legs = y.reshape(-1, 1).expand(NS, 5)  # the kernels' (Ns, N) leg momenta
    assert bath.closure.h_eff_over_hubble(legs).shape == (NS, 5, 3, 3)
    for p in parts:  # what the march does before recording telemetry on the validation grid
        p.prepare(torch.zeros(1, 0))
    d = bath.mixing_diagnostics(grid)
    assert d["gap_over_H"] > 0.0 and math.isfinite(d["max_h_over_delta"])


def test_the_null_regime_raises_no_alarm(caplog):
    # osc_scale=0 makes H_eff diagonal AND degenerate, so gap/H is zero by construction: the null run
    # must not report a false adiabaticity failure
    null, _, diag0, y0 = _build(osc_scale=0.0)
    _degenerate(diag0)
    with caplog.at_level("WARNING"):
        caplog.clear()
        null.mixing_diagnostics(y0)
    assert null.mixing_diagnostics(y0)["gap_over_H"] < 30.0
    assert not [r for r in caplog.records if "mixing closure" in r.message]


def test_breakdown_works_per_diagonal():
    bath, _, _, y = _build()
    net, _ = bath.get_collision_breakdown(y, nsamples=16, ip=1, by_process=True)
    assert net.net.shape == (NS,)
