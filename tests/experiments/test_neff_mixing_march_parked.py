"""Rot guard for the PARKED full-mixing approach (`parked/mixing_march.py` +
`parked/signed_particle.py`).

Nothing in production imports either module, so nothing else would notice them breaking -- and the
full approach (all 9 components of F marched as one coupled sector) is still a goal. These tests
keep the half that RUNS without the removed stepper hooks honest: the sector bath assembles, one
shared draw yields all nine components plus the 9x9 relaxation matrix, and the sector diagnostics
work. That is exactly the surface `scripts/mixing_dictionary_driver.py` (T2g) uses.
"""

import pytest
import torch

from beans.particle import EquilibriumParticle, LearnedParticle
from experiments.neff import mixing as mx
from experiments.neff.particle import EMParticle
from parked.mixing_march import NeffMixingSector
from parked.signed_particle import SignedLearnedParticle

ME, T, NS = 0.5110, 1.0, 3


@pytest.fixture(autouse=True)
def dtype64():
    torch.set_default_dtype(torch.float64)
    yield


def _build(osc_scale=1.0):
    torch.manual_seed(0)
    electron = EMParticle(
        mass=ME,
        is_boson=False,
        temperature=T,
        dofs=4,
        mass0=ME,
        n_dist=8,
        num_quad=16,
        quadrature="hermgauss",
        photon_dofs=2,
    )
    photon = EquilibriumParticle(
        mass=0.0,
        is_boson=True,
        temperature=T,
        dofs=2,
        mass0=ME,
        learn_temperature=True,
        net=electron.net,
        n_dist=8,
        num_quad=16,
    )
    diag = [
        LearnedParticle(
            mass=0.0,
            is_boson=False,
            temperature=T,
            dofs=2,
            mass0=ME,
            generator_kwargs={"n_dist": 5, "conc_floor": 0.5, "rate_floor": 0.01},
        )
        for _ in range(3)
    ]
    signed = [
        SignedLearnedParticle(
            mass=0.0,
            temperature=T,
            dofs=2,
            mass0=ME,
            eps_floor=1e-3,
            generator_kwargs={"n_dist": 5},
        )
        for _ in range(6)
    ]
    parts = torch.nn.ModuleList([electron, *diag, *signed, photon])
    bath = NeffMixingSector(
        me=ME,
        GF=1.1664e-11,
        sin2w=0.231,
        particles=parts,
        mP=1.221e22,
        mass0=ME,
        processes="all",
        osc_scale=osc_scale,
        em_coupling=False,
    )
    for p in parts:
        p.set_logx(-2.0)
    for s in signed:
        s.install_dictionary(diag[0])
    condition = torch.zeros(NS, 0)
    for p in parts:
        p.prepare(condition)
    y, _ = diag[0].sample_outer(1)
    return bath, y.reshape(-1).detach()


def test_the_parked_sector_still_assembles_all_nine_components_from_one_draw():
    bath, y = _build()
    sector = bath.coupled_sector()
    assert sector.bath_ips == list(range(1, 1 + mx.N_COMPONENTS))
    assert sector.draw_ip == 1  # R_ee: every free neutrino leg and the shared outer draw
    terms, K = bath.get_sector_step_terms(y, nsamples=16)
    assert len(terms) == mx.N_COMPONENTS
    assert K.shape == (NS, mx.N_COMPONENTS, mx.N_COMPONENTS)
    assert bool(torch.isfinite(K).all())
    step = torch.stack([t.step_term for t in terms], dim=-1)
    assert step.shape == (NS, mx.N_COMPONENTS) and bool(torch.isfinite(step).all())


def test_the_parked_sector_rejects_madnis():
    # the (Ns, 9, N) matrix integrand has no scalar training weight; _init_madnis must refuse
    # rather than arm a stash _finish_train_stash never finishes
    bath, _ = _build()
    with pytest.raises(NotImplementedError, match="MadNIS"):
        bath.process_list[0]._init_madnis(torch.device("cpu"), None)


def test_the_parked_sector_diagnostics_still_report():
    bath, y = _build()
    d = bath.sector_diagnostics(y)
    assert set(d) == {"gap_over_H", "psd_violation", "osc_rate"}
    assert d["gap_over_H"] > 100.0 and d["osc_rate"] > 0.0


def test_zero_osc_scale_leaves_the_parked_sector_exactly_diagonal():
    bath, y = _build(osc_scale=0.0)
    terms, K = bath.get_sector_step_terms(y, nsamples=16)
    off = K - torch.diag_embed(torch.diagonal(K, dim1=-2, dim2=-1))
    assert float(off.abs().max()) == 0.0  # K diagonal -> the matrix branch IS the scalar branch
    step = torch.stack([t.step_term for t in terms], dim=-1)
    assert float(step[:, len(mx.DIAG_COMPONENTS) :].abs().max()) == 0.0
