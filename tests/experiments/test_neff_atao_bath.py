"""NeffATAO's bath wiring: the per-eigenstate process lists, the frame meters, and rho_nu."""

import pytest
import torch
from omegaconf import OmegaConf

from beans.madnis import MadnisSampler, TrainStash
from experiments.neff import atao
from tests.beans.conftest import MADNIS_CFG, TRAIN_CFG
from tests.experiments.neff_atao_fixtures import NS
from tests.experiments.neff_atao_fixtures import build as _build
from tests.experiments.neff_atao_fixtures import degenerate as _degenerate
from tests.experiments.neff_atao_fixtures import heat as _heat

N = atao.N_FLAVOURS


def test_every_eigenstate_gets_its_own_process_list():
    """Each of the four families is instantiated once per eigenstate and projected onto it."""
    bath, _, _, _ = _build(processes="all")
    for i, ip in enumerate(bath.nu_ips):
        procs = bath.process_list_by_particle[ip]
        assert len(procs) == 4  # self, pair, e-scattering, annihilation
        assert all(p.idxs_in[0] == ip for p in procs)
        assert all(p.species == i for p in procs)
    assert len(bath.process_list) == 4 * N


def test_the_neutrino_sector_must_be_three_singly_occupied_eigenstates():
    """An eigenvalue index cannot carry two flavour slots, and there are exactly three of them."""
    with pytest.raises(AssertionError, match="dofs=2"):
        _build(dofs=(2, 2, 4))
    with pytest.raises(AssertionError, match="eigenstates"):
        _build(dofs=(2, 2))


def test_the_atao_step_term_is_a_scalar_patankar_term():
    """The matrix path exits on the standard scalar contract the solver inverts."""
    bath, _, _, y = _build()
    for ip in bath.nu_ips:
        term = bath.get_collision_step_term(y, nsamples=32, ip=ip)
        assert term.step_term.shape == (NS,) and term.std.shape == (NS,)
        assert term.kappa.shape == (NS,) and bool((term.kappa >= 0).all())
        assert bool(torch.isfinite(term.step_term).all())


def test_the_madnis_training_stash_is_left_consumable():
    """The overridden contribution still finishes the stash FlowTrainer.step consumes."""
    bath, _, _, y = _build()
    proc = bath.process_list_by_particle[1][0]
    cfg = OmegaConf.merge(MADNIS_CFG, {"training": TRAIN_CFG})
    proc.madnis = MadnisSampler(proc, cfg, torch.device("cpu"))
    y1 = y.reshape(-1, 1)
    proc.madnis.train_denom = torch.ones(NS, 1)  # the bath's 2*E1*H, which this call bypasses
    torch.manual_seed(31)
    proc.collision_contribution(8, y1=y1, breakdown=False, for_training=True)
    assert isinstance(proc.madnis.stash, TrainStash)


def test_the_flavour_matrix_is_frame_independent_only_when_the_eigenstates_agree():
    """F = f*1 in every frame for a degenerate state, and carries a coherence otherwise."""
    bath, _, diag, y = _build()
    _degenerate(diag)
    R, imag = bath.state.matrices(y)
    f = bath.state.occupancies(y)
    assert imag is None  # delta_CP = 0, and the kernels are told so
    assert torch.allclose(R, torch.diag_embed(f), atol=1e-14)
    _heat(diag[0], 0.5)
    R, _ = bath.state.matrices(y)
    off = R - torch.diag_embed(R.diagonal(dim1=-2, dim2=-1))
    assert float(off.abs().max()) > 0.0


def test_flavour_occupancies_are_a_partition_of_the_marched_ones():
    """The flavour occupancies sum to the eigenstate ones and coincide when degenerate."""
    bath, _, diag, y = _build()
    fl = bath.state.flavour_occupancies(y)
    assert torch.allclose(fl.sum(dim=-1), bath.state.occupancies(y).sum(dim=-1), atol=1e-14)
    _degenerate(diag)
    f = bath.state.occupancies(y)
    assert torch.allclose(bath.state.flavour_occupancies(y), f, atol=1e-14)


def test_the_diagnostics_report_both_atao_conditions():
    """The meter set the scan collectors read, and a frame rate far below the oscillation rate."""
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
    assert out["gap_over_H"] > 30.0
    assert out["atao_risk"] >= 0.0
    assert all(v == v for v in out.values())
    # frame_rate_over_gap finite-differences against the previous call, so it appears one step in
    for p in parts:
        p.set_logx(-1.5)
        p.prepare(torch.zeros(NS, 0))
    out = bath.atao_diagnostics(y)
    assert 0.0 <= out["frame_rate_over_gap"] < 1e-2


def test_the_gap_alarm_is_gated_on_the_state_being_split():
    """Both dropped terms commute with a degenerate rho, so only a split state under a slow frame
    is a real warning."""
    bath, _, diag, y = _build(logx=-6.0)  # deep enough that min omega/H is tiny
    _degenerate(diag)
    out = bath.atao_diagnostics(y)
    assert out["gap_over_H"] < 30.0 and out["atao_risk"] == 0.0
    assert not bath._risk_alarmed

    _heat(diag[0], 0.5)
    out = bath.atao_diagnostics(y)
    assert out["f_split"] > 0.1  # split now, but not where the frame is slow
    assert out["atao_risk"] < 1e-2
    assert not bath._risk_alarmed

    hubble = bath.get_hubble
    bath.get_hubble = lambda *a, **k: hubble(*a, **k) * 1e12  # no pair adiabatic anywhere
    out = bath.atao_diagnostics(y)
    assert out["atao_risk"] > 1e-2
    assert bath._risk_alarmed


def test_the_split_meter_is_number_weighted_not_a_raw_max():
    """A factor-3 split on the emptiest mode must not dominate the meter the way a raw max does."""
    bath, _, _, y = _build()
    f = (1.0 / (torch.exp(y) + 1.0))[:, None].repeat(1, N)
    f[y.argmax(), 0] *= 3.0
    bath.state.occupancies = lambda _y: f
    out = bath.atao_diagnostics(y)
    raw_max = float(((f.amax(dim=-1) - f.amin(dim=-1)) / f.mean(dim=-1)).max())
    assert out["f_split"] < 0.5 * raw_max


def test_the_frame_is_solved_per_row_of_the_conditional_batch():
    """H_eff keeps the batch axis, so rows with different electron densities get their own frame."""
    bath, _, _, y = _build()
    e = bath.electron
    rho = (e.get_energy_density() + e.get_pressure_density()).reshape(-1)
    assert rho.shape[0] == NS
    assert bath.frame.h_eff(y).shape == (NS, N, N)


def test_the_self_potential_matrix_carries_the_exact_species_energies():
    """Tr rho_nu is the total neutrino energy density exactly: the quadrature weights only the
    projectors, never the sizes."""
    bath, _, diag, _ = _build(self_potential=True)
    m = bath._rho_nu()
    assert m.shape[-2:] == (3, 3)
    total = sum(float(p.get_energy_density().reshape(-1)[0]) for p in diag)
    assert float(m[0].diagonal().sum()) == pytest.approx(total, rel=1e-12)
    assert torch.allclose(m, m.mT, atol=1e-14 * float(m.abs().max()))


def test_the_self_potential_collapses_to_one_control_point():
    """The prepared batch is an outer sample count, so rho_nu must not inherit its length."""
    bath, _, diag, y = _build(self_potential=True)
    _heat(diag[0], 0.4)
    assert diag[0].condition.shape == (NS, 0)
    bath.on_iterate()
    assert bath.frame._rho_nu.shape == (1, 3, 3)
    assert set(bath.atao_diagnostics(y))


def test_on_iterate_is_what_puts_the_self_potential_in_the_frame():
    """The frame reads a cached rho_nu -- computing it inline would recurse V(y) into V(y) -- and
    switching the term off leaves the frame bit-for-bit untouched."""
    bath, _, diag, y = _build(self_potential=True)
    _heat(diag[0], 0.4)  # break the degeneracy, else the traceless part vanishes by construction
    assert bath.frame._rho_nu is None
    before, _ = bath.frame.frame(y)
    bath.on_iterate()
    assert bath.frame._rho_nu is not None and bath.frame.rho_nu_split > 0.0
    after, _ = bath.frame.frame(y)
    assert float((after - before).abs().max()) > 0.0

    off, _, diag_off, y_off = _build(self_potential=False)
    _heat(diag_off[0], 0.4)
    before_off, _ = off.frame.frame(y_off)
    off.on_iterate()
    assert off.frame._rho_nu is None
    assert torch.equal(off.frame.frame(y_off)[0], before_off)
