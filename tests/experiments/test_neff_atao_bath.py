"""Bath-level wiring of the ATAO path: the five-particle layout, the standard per-species step term
(scalar integrand, SCALAR Patankar rate), the em_coupling the V8 closure had to refuse, and the
frame meters.
"""

import pytest
import torch

from beans.madnis import ArmedStash
from beans.particle import tilt_weight
from experiments.neff import atao
from tests.beans.test_madnis_sampling import MADNIS_CFG
from tests.experiments.neff_atao_fixtures import NS, NULL_ANGLES
from tests.experiments.neff_atao_fixtures import build as _build
from tests.experiments.neff_atao_fixtures import degenerate as _degenerate
from tests.experiments.neff_atao_fixtures import heat as _heat

N = atao.N_FLAVOURS

# --- layout ----------------------------------------------------------------------------------------


def test_bath_layout_is_the_plain_five_particle_one():
    bath, parts, diag, _ = _build()
    assert len(parts) == 2 + N
    assert bath.state.particles == diag
    assert bath.photon is parts[-1]
    assert bath._nu_ips == [1, 2, 3]  # standard per-species EM flux path
    assert bath.flux_keys == [1, 2, 3]


def test_every_eigenstate_gets_its_own_process_list():
    bath, _, _, _ = _build(processes="all")
    for i, ip in enumerate(bath._nu_ips):
        procs = bath.process_list_by_particle[ip]
        assert len(procs) == 4  # self, pair, e-scattering, annihilation
        assert all(p.idxs_in[0] == ip for p in procs)  # observed leg == this species
        assert all(p.species == i for p in procs)  # ... and it is projected onto its own state
    assert len(bath.process_list) == 4 * N


def test_a_species_carrying_more_than_one_eigenstate_is_refused():
    # dofs = 2 per eigenstate (nu + nubar). The V8 merge (one species carrying two flavour slots)
    # has no meaning here: there is no flavour to merge, only an eigenvalue index.
    with pytest.raises(AssertionError, match="dofs=2"):
        _build(dofs=(2, 2, 4))


def test_the_nu_to_em_coupling_needs_no_special_case():
    """The V8 closure refused em_coupling because its flavour exchange rode inside the committed
    fit change. ATAO marches ordinary species, so the exact flux identity holds per species and the
    EM sink just sums the three."""
    bath, _, _, _ = _build(em_coupling=True)
    assert bath.coupling_source_ips() == (1, 2, 3)


# --- the step term: the STANDARD path ---------------------------------------------------------------


def test_step_term_shapes_and_the_scalar_patankar_rate():
    bath, _, _, y = _build()
    for ip in bath._nu_ips:
        term = bath.get_collision_step_term(y, nsamples=32, ip=ip)
        assert term.step_term.shape == (NS,) and term.std.shape == (NS,)
        assert term.kappa.shape == (NS,) and bool((term.kappa >= 0).all())
        assert bool(torch.isfinite(term.step_term).all())


def test_the_bath_adds_no_source_beyond_the_collision_term():
    """There is no exchange source under ATAO: the step term IS the projected collision term, and
    the rate the solver inverts is its own kappa. Nothing to keep zero-sum by hand."""
    bath, _, _, y = _build()
    torch.manual_seed(3)
    p = bath.particles[1]
    term = bath.get_collision_step_term(y, nsamples=32, ip=1, for_training=False)
    weight = tilt_weight(y**2, p.get_energy(y).reshape(-1).clamp(min=bath.tiny), p.g_power)
    assert torch.equal(term.step_term, weight * term.c_over_h)


def test_the_madnis_training_stash_is_left_consumable():
    # FlowTrainer.step consumes a TrainStash; the sampler arms an ArmedStash that every
    # collision_contribution override has to finish.
    bath, _, _, y = _build()
    proc = bath.process_list_by_particle[1][0]
    proc._init_madnis(torch.device("cpu"), MADNIS_CFG)
    y1 = y.reshape(-1, 1)
    proc.madnis.stash = ArmedStash(  # full-grid stash: finish_stash resamples from it
        torch.zeros(NS * 8, proc.madnis.dim),
        torch.zeros(NS * 8),
        torch.zeros(NS * 8, proc.madnis.condition.dim),
        (NS, 8),
        torch.ones(NS),
    )
    torch.manual_seed(31)
    proc.collision_contribution(8, y1=y1, breakdown=False, for_training=True)
    assert not isinstance(proc.madnis.stash, ArmedStash)


# --- the state and its meters ------------------------------------------------------------------------


def test_the_flavour_matrix_is_frame_independent_only_when_the_eigenstates_agree():
    bath, _, diag, y = _build()
    _degenerate(diag)
    R, imag = bath.state.matrices(y)
    f = bath.state.occupancies(y)
    assert imag is None  # delta_CP = 0: Im[F] is IDENTICALLY zero, and the kernels are told so
    assert torch.allclose(R, torch.diag_embed(f), atol=1e-14)  # F = f*1 in every frame
    _heat(diag[0], 0.5)
    R, _ = bath.state.matrices(y)
    off = R - torch.diag_embed(R.diagonal(dim1=-2, dim2=-1))
    assert float(off.abs().max()) > 0.0  # ... and a coherence otherwise


def test_flavour_occupancies_are_a_partition_of_the_marched_ones():
    bath, _, diag, y = _build()
    fl = bath.state.flavour_occupancies(y)
    assert torch.allclose(fl.sum(dim=-1), bath.state.occupancies(y).sum(dim=-1), atol=1e-14)
    _degenerate(diag)
    f = bath.state.occupancies(y)
    assert torch.allclose(bath.state.flavour_occupancies(y), f, atol=1e-14)


def test_the_diagnostics_report_both_atao_conditions():
    bath, parts, _, y = _build()
    out = bath.atao_diagnostics(y)
    assert set(out) == {
        "gap_over_H",
        "f_split",
        "atao_risk",
        "rho_nu_split",
        "rho_nu_e",
        "rho_nu_mu",
        "rho_nu_tau",
        "transfer_ee",
    }
    assert out["gap_over_H"] > 30.0  # deeply adiabatic at these scales
    assert out["atao_risk"] >= 0.0  # the alarm's gate: a degenerate state cannot violate ATAO
    assert all(v == v for v in out.values())
    # the frame-rate meter is a finite difference against the previous call, so it appears one step
    # in -- and the frame turns far more slowly than it oscillates
    for p in parts:
        p.set_logx(-1.5)
        p.prepare(torch.zeros(NS, 0))
    out = bath.atao_diagnostics(y)
    assert 0.0 <= out["frame_rate_over_gap"] < 1e-2


def test_the_null_arm_puts_the_frame_at_the_identity_and_raises_no_alarm():
    bath, _, _, y = _build(**NULL_ANGLES)
    _, V = bath.frame.frame(y)
    assert torch.equal(V, torch.eye(N).expand_as(V))
    bath.atao_diagnostics(y)
    assert not bath._alarmed


def test_the_gap_alarm_is_gated_on_the_state_being_split():
    """At the start of the Run C window (T ~ 50 MeV) the top-y modes have omega/H < 1, and the
    unconditional alarm fired on every arm of scan40 (§12.14). It should not: both terms ATAO drops
    carry a commutator with rho_m, so a DEGENERATE state satisfies the scheme exactly whatever the
    frame does -- and where the frame IS slow there are no neutrinos, so even a split state puts
    nothing at risk. Only a genuinely slow frame under the occupied modes is a warning."""
    bath, _, diag, y = _build(logx=-6.0)  # x = 2.5e-3, i.e. T ~ 200 MeV: min omega/H is tiny
    _degenerate(diag)
    out = bath.atao_diagnostics(y)
    assert out["gap_over_H"] < 30.0 and out["atao_risk"] == 0.0
    assert not bath._alarmed  # degenerate: nothing to violate

    _heat(diag[0], 0.5)
    out = bath.atao_diagnostics(y)
    assert out["f_split"] > 0.1  # the state IS split now ...
    assert out["atao_risk"] < 1e-2  # ... but not where the frame is slow
    assert not bath._alarmed

    hubble = bath.get_hubble
    bath.get_hubble = lambda *a, **k: hubble(*a, **k) * 1e12  # no pair adiabatic anywhere
    out = bath.atao_diagnostics(y)
    assert out["atao_risk"] > 1e-2
    assert "atao_risk" in bath._alarmed  # split AND slow under the occupied modes: a real warning


def test_the_split_meter_is_number_weighted_not_a_raw_max():
    """A raw max of (f_max - f_min)/f_mean over the whole grid lands in the exponential tail where
    f ~ 1e-20 and three separately pretrained networks disagree by O(1) -- a null arm whose frame is
    the identity to machine precision reads 2.9 on it. The meter is sum_y y^3 |f_i - f_j| / sum_y
    y^3 f_mean instead, so a split carries only the neutrinos it actually holds."""
    bath, _, _, y = _build()
    f = (1.0 / (torch.exp(y) + 1.0))[:, None].repeat(1, N)
    f[y.argmax(), 0] *= 3.0  # a factor-3 split, on the emptiest mode of the grid
    bath.state.occupancies = lambda _y: f
    w = y**3
    expected = float((w * (f[:, 0] - f[:, 1]).abs()).sum() / (w * f.mean(dim=-1)).sum())
    out = bath.atao_diagnostics(y)
    assert out["f_split"] == pytest.approx(expected, rel=1e-12)
    assert out["f_split"] < 0.5 * float(((f.amax(dim=-1) - f.amin(dim=-1)) / f.mean(dim=-1)).max())


def test_the_frame_never_reads_a_single_row_of_a_batched_quantity():
    """The V8 closure collapsed rho_e + P_e onto row 0, which is what confined mixing to
    unconditional runs. H_eff is per row here, so a batch whose rows differ gives different frames."""
    bath, parts, _, y = _build()
    e = bath.electron
    rho = (e.get_energy_density() + e.get_pressure_density()).reshape(-1)
    assert rho.shape[0] == NS
    H = bath.frame.h_eff(y)
    assert H.shape == (NS, N, N)


def test_the_bath_refuses_a_neutrino_sector_that_is_not_three_eigenstates():
    with pytest.raises(AssertionError, match="eigenstates"):
        _build(dofs=(2, 2))


# --- the nu self-potential -----------------------------------------------------------------------


def test_the_self_potential_matrix_carries_the_exact_species_energies():
    """rho_nu's trace is the total neutrino energy density, EXACTLY -- the quadrature only weights
    each eigenstate's projector, never its size (ATAOState.energy_matrix). That is what keeps a
    learned f's tail, where the y^3 measure has its largest weights, from setting the frame."""
    bath, parts, diag, _ = _build(self_potential=True)
    m = bath._rho_nu()
    assert m.shape[-2:] == (3, 3)
    total = sum(float(p.get_energy_density().reshape(-1)[0]) for p in diag)
    assert float(m[0].diagonal().sum()) == pytest.approx(total, rel=1e-12)
    assert torch.allclose(m, m.mT, atol=1e-14 * float(m.abs().max()))


def test_the_self_potential_collapses_to_one_control_point():
    """The neutrinos' prepared batch is the OUTER SAMPLE COUNT, not a control-point grid, and with
    no condition axes every one of those rows is the same control point. rho_nu has to collapse to
    one: keeping the rows would pin the frame to that batch size, and the frame is also evaluated
    on the telemetry and eval grids, whose lengths are unrelated. That bit the first smoke march --
    it marched fine and died in `atao_diagnostics` on the first committed step."""
    bath, parts, diag, y = _build(self_potential=True)
    _heat(diag[0], 0.4)
    assert diag[0].condition.shape == (NS, 0)  # NS rows in, one control point out
    bath.on_iterate()
    assert bath.frame._rho_nu.shape == (1, 3, 3)
    assert set(bath.atao_diagnostics(y))


def test_on_iterate_is_what_puts_the_self_potential_in_the_frame():
    """The frame reads a CACHED rho_nu and never triggers the integral itself -- otherwise the
    momentum integral over V(y) would recurse into V(y). `Bath.on_iterate` is the one place the
    fixed point advances, and the stepper calls it once per Picard iterate."""
    bath, parts, diag, y = _build(self_potential=True)
    _heat(diag[0], 0.4)  # break the degeneracy, else the traceless part is zero by construction
    assert bath.frame._rho_nu is None  # nothing before the first iterate
    before, _ = bath.frame.frame(y)
    bath.on_iterate()
    assert bath.frame._rho_nu is not None and bath.frame.rho_nu_split > 0.0
    after, _ = bath.frame.frame(y)
    assert float((after - before).abs().max()) > 0.0


def test_the_self_potential_can_be_switched_off():
    """FPV drop the term, B21 keep it; the OFF arm is the comparison, so it has to be reachable
    and to leave the frame bit-for-bit where it was."""
    bath, parts, diag, y = _build(self_potential=False)
    _heat(diag[0], 0.4)
    before, _ = bath.frame.frame(y)
    bath.on_iterate()
    assert bath.frame._rho_nu is None
    assert torch.equal(bath.frame.frame(y)[0], before)
