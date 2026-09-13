"""Shared doubles for the experiments tests: the EM electron surface every neff test builds on."""

import pytest
import torch

from experiments.neff.particle import EMParticle

ME = 0.51099895  # MeV
DOFS_E = 4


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


def em_kwargs(**overrides):
    return EM_KWARGS | overrides


def em_particle(**overrides):
    return EMParticle(**em_kwargs(**overrides))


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
