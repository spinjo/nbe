"""Shared mixing bath fixtures, in both layouts the bath supports.

`build` is the V6 five-particle one, [e, nu_e, nu_mu, nu_tau, photon] at dofs 2/2/2; `build2` is the
V8 two-state [e, nu_e, nu_x, photon] at dofs 2/4, where nu_x carries the mu and tau flavour slots.
Used by the bath-wiring tests and by the diagonal-limit A/B against the no-mixing operator. Kept out
of a conftest so the constants (NS, NDIAG, ME) can be imported by name.
"""

import torch

from beans.particle import EquilibriumParticle, LearnedParticle
from experiments.neff import mixing as mx
from experiments.neff.bath import NeffMixing
from experiments.neff.particle import EMParticle

ME, T, NDIST, NS = 0.5110, 1.0, 6, 4
NDIAG = len(mx.DIAG_COMPONENTS)
GF, SIN2W = 1.1664e-11, 0.231


def build(
    osc_scale=1.0,
    processes="all",
    em_coupling=True,
    seed=0,
    logx=-2.0,
    dofs=None,
    **bath_kwargs,
):
    """(bath, particles, species, y) with the marched neutrino species randomly initialised.

    `dofs` is one entry per marched species, 2 per flavour slot; the default is the V6 three-diagonal
    layout. `build2` is the V8 two-state one.
    """
    dofs = [2] * NDIAG if dofs is None else list(dofs)
    torch.manual_seed(seed)
    electron = EMParticle(
        mass=ME,
        is_boson=False,
        temperature=T,
        dofs=4,
        mass0=ME,
        n_dist=12,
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
    bath = NeffMixing(
        me=ME,
        GF=GF,
        sin2w=SIN2W,
        particles=parts,
        mP=1.221e22,
        mass0=ME,
        processes=processes,
        osc_scale=osc_scale,
        em_coupling=em_coupling,
        **bath_kwargs,
    )
    for p in parts:
        p.set_logx(logx)
    condition = torch.zeros(NS, 0)
    for p in parts:
        p.prepare(condition)
    y, _ = diag[0].sample_outer(1)
    return bath, parts, diag, y.reshape(-1).detach()


def build2(dofs=(2, 4), **kwargs):
    """The V8 two-state layout: (bath, particles, [nu_e, nu_x], y) at dofs 2/4."""
    return build(dofs=dofs, **kwargs)


def heat(p, b):
    """Distort one diagonal so the flavours stop being degenerate (dF != 0 -> the closure lives).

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
    """Make the three flavours identical, as the shared pretrain leaves them at x0 (dF == 0)."""
    for p in diag[1:]:
        p.load_state_dict(diag[0].state_dict())
        p.prepare(torch.zeros(NS, 0))
