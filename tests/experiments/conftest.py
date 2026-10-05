"""Shared experiments-test doubles: the EM electron, the ATAO bath, random QKE inputs."""

from functools import partial

import pytest
import torch

from beans.mlp import MLP
from beans.particle import LearnedParticle
from experiments.neff.bath import NeffATAO
from experiments.neff.mixing import N_FLAVOURS
from experiments.neff.particle import EMParticle, PhotonParticle

ME = 0.51099895  # MeV
DOFS_E = 4
GF = 1.1664e-11
MP = 1.221e22
NULL_ANGLES = {"sin2_th12": 0.0, "sin2_th13": 0.0, "sin2_th23": 0.0}

# the chi^2 minimum of Escudero et al. 2603.22391: phi at 10 MeV, A' at r = 2.01
PHI_AP = [
    {"dofs": 2, "mass": 10.0, "r_scaled": False},
    {"dofs": 3, "mass": 20.1, "r_scaled": False},
]
MLP_HEAD = partial(MLP, hidden_channels=8, hidden_layers=2, activation="tanh")


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


EM_KWARGS = dict(
    mass=ME,
    is_boson=False,
    temperature=1.0,
    dofs=DOFS_E,
    mass0=ME,  # the comoving reference mass, independent of `mass`
    num_quad=64,
    n_dist=100,
    photon_dofs=2,
)


def hermgauss_em_kwargs(**overrides):
    return EM_KWARGS | {"quadrature": "hermgauss"} | overrides


def em_particle(**overrides):
    return EMParticle(**(EM_KWARGS | overrides))


def prepare(parts, logx, condition=None):
    condition = torch.zeros(1, 0) if condition is None else condition
    for p in parts:
        p.set_logx(logx)
        p.prepare(condition)


class RecordingTelemetry:
    """The Telemetry recorder surface, keeping only the open slot."""

    def __init__(self):
        self.begin_step()

    def begin_step(self):
        self.step, self.species, self.picard = {}, {}, {}

    def rec(self, name, value):
        self.step[name] = value

    def rec_species(self, name, seq):
        self.species[name] = None if seq is None else list(seq)

    def rec_iter(self, name, value):
        self.picard.setdefault(name, []).append(value)


def mandelstams(batch, seed):
    gen = torch.Generator().manual_seed(seed)
    s = 3.0 + torch.rand(batch, generator=gen, dtype=torch.float64)
    t = -torch.rand(batch, generator=gen, dtype=torch.float64)
    me2, gf2 = 0.26, 1.36e-22  # the W maps take the comoving scalars, not batched fields
    u = 2 * me2 - s - t
    return s, t, u, me2, gf2


def random_frames(batch, seed):
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(batch, 3, 3, generator=gen, dtype=torch.float64))
    return q


def random_density(batch, seed):
    """A PSD real-symmetric F with eigenvalues in [0, 1), i.e. what ATAO's V diag(f) V^T is."""
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(batch, 3, 3, generator=gen, dtype=torch.float64))
    f = torch.rand(batch, 3, generator=gen, dtype=torch.float64)
    return q @ torch.diag_embed(f) @ q.mT


# ATAO bath: [e, nu_1, nu_2, nu_3, photon], one eigenstate per neutrino species
ATAO_T, ATAO_NDIST, ATAO_NS = 1.0, 6, 4


def build_atao(
    processes="all", em_coupling=False, seed=0, logx=-2.0, thermal_mass=False, **bath_kwargs
):
    """(bath, particles, eigenstates, y) with the three marched eigenstates randomly initialised."""
    torch.manual_seed(seed)
    electron = em_particle(
        temperature=ATAO_T,
        n_dist=12,
        num_quad=16,
        quadrature="hermgauss",
        thermal_mass=thermal_mass,
    )
    photon = PhotonParticle(
        electron,
        mass=0.0,
        is_boson=True,
        temperature=ATAO_T,
        dofs=2,
        mass0=ME,
        n_dist=12,
        num_quad=16,
    )
    diag = [
        LearnedParticle(
            mass=0.0,
            is_boson=False,
            temperature=ATAO_T,
            dofs=2,
            mass0=ME,
            generator_kwargs={"n_dist": ATAO_NDIST, "conc_floor": 0.5, "rate_floor": 0.01},
        )
        for _ in range(N_FLAVOURS)
    ]
    parts = torch.nn.ModuleList([electron, *diag, photon])
    bath = NeffATAO(
        me=ME,
        GF=GF,
        particles=parts,
        mP=MP,
        mass0=ME,
        processes=processes,
        em_coupling=em_coupling,
        **bath_kwargs,
    )
    for p in parts:
        p.set_logx(logx)
    for p in parts:
        p.prepare(torch.zeros(ATAO_NS, 0))
    y, _ = diag[0].sample_outer(1)
    return bath, parts, diag, y.reshape(-1).detach()


def heat(p, b):
    """Shift one eigenstate's rate channel by b (b > 0: colder), breaking the degeneracy."""
    gen = p.generator.mixture
    with torch.no_grad():
        gp = p.net.generator_params
        raw = gp.reshape(*gp.shape[:-1], gen.n_dist, gen.CHANNELS).clone()
        raw[..., 1] += b
        gp.copy_(raw.reshape(gp.shape))
    p.prepare(torch.zeros(ATAO_NS, 0))


def degenerate(diag):
    """Make the three eigenstates identical, so F = f*1 in every frame."""
    for p in diag[1:]:
        p.load_state_dict(diag[0].state_dict())
        p.prepare(torch.zeros(ATAO_NS, 0))
