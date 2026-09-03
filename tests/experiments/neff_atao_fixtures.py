"""Shared ATAO bath fixture: [e, nu_1, nu_2, nu_3, photon] at dofs 2/2/2, one eigenstate per species.

Used by the bath-wiring tests and by the diagonal-limit A/B against the no-mixing operator. ATAO-
specific, so it stays out of the shared conftest.
"""

import torch

from beans.particle import EquilibriumParticle, LearnedParticle
from experiments.neff.atao import N_FLAVOURS
from experiments.neff.bath import NeffATAO
from tests.experiments.conftest import ME, em_particle

T, NDIST, NS = 1.0, 6, 4
GF, SIN2W = 1.1664e-11, 0.231
GV, GA = -0.5 + 2.0 * SIN2W, -0.5  # tree-level at SIN2W, the fixtures' reference point
NULL_ANGLES = {"sin2_th12": 0.0, "sin2_th13": 0.0, "sin2_th23": 0.0}


def build(processes="all", em_coupling=False, seed=0, logx=-2.0, dofs=None, **bath_kwargs):
    """(bath, particles, species, y) with the three marched eigenstates randomly initialised.

    `dofs` is one entry per marched species and defaults to one eigenstate each; the refusal tests
    pass a wrong layout."""
    dofs = [2] * N_FLAVOURS if dofs is None else list(dofs)
    torch.manual_seed(seed)
    electron = em_particle(temperature=T, n_dist=12, num_quad=16, quadrature="hermgauss")
    photon = EquilibriumParticle(
        mass=0.0,
        is_boson=True,
        temperature=T,
        dofs=2,
        mass0=ME,
        learn_temperature=True,
        net=electron.net,
        n_dist=12,
        num_quad=16,
    )
    diag = [
        LearnedParticle(
            mass=0.0,
            is_boson=False,
            temperature=T,
            dofs=d,
            mass0=ME,
            generator_kwargs={"n_dist": NDIST, "conc_floor": 0.5, "rate_floor": 0.01},
        )
        for d in dofs
    ]
    parts = torch.nn.ModuleList([electron, *diag, photon])
    bath = NeffATAO(
        me=ME,
        GF=GF,
        gV=GV,
        gA=GA,
        particles=parts,
        mP=1.221e22,
        mass0=ME,
        processes=processes,
        em_coupling=em_coupling,
        # the scalar operator these tests A/B against carries ONE flavour-blind (gV, gA), so the
        # fixture keeps the ATAO bath on the same scalar path rather than a per-flavour scheme
        **{"coupling_scheme": "gv_ga", "self_potential": False, **bath_kwargs},
    )
    for p in parts:
        p.set_logx(logx)
    condition = torch.zeros(NS, 0)
    for p in parts:
        p.prepare(condition)
    y, _ = diag[0].sample_outer(1)
    return bath, parts, diag, y.reshape(-1).detach()


def heat(p, b):
    """Distort one eigenstate so the three stop being degenerate (F stops being frame-independent).

    A shift of the mixture's rate channel: b > 0 raises every component's rate (a colder spectrum),
    b < 0 lowers it. Deliberately not an exact exp(-b*E) reweight -- these tests need a distortion
    with a sign, not a calibrated temperature shift."""
    gen = p.generator.generator
    with torch.no_grad():
        gp = p.net.generator_params
        raw = gp.reshape(*gp.shape[:-1], gen.n_dist, gen.CHANNELS).clone()
        raw[..., 1] += b
        gp.copy_(raw.reshape(gp.shape))
    p.prepare(torch.zeros(NS, 0))


def degenerate(diag):
    """Make the three eigenstates identical, as the shared pretrain leaves them at x0. Then
    F = f*1 in EVERY frame, so the operator has to collapse onto the scalar one."""
    for p in diag[1:]:
        p.load_state_dict(diag[0].state_dict())
        p.prepare(torch.zeros(NS, 0))
