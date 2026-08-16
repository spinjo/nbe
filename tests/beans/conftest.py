"""Shared doubles for the beans tests: the direct-params particle and a mock-process bath.

fp64 is the default throughout -- the Gauss-Newton solve's conditioning depends on it, and
`tests/conftest.py` restores the caller's dtype afterwards.
"""

from functools import partial

import pytest
import torch
from omegaconf import OmegaConf

from beans.bath import Bath, CollisionTerm
from beans.particle import LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)
# full config (as the bath receives from cfg.collision.madnis); training off -> no FlowTrainer
MADNIS_CFG = OmegaConf.create(
    dict(
        enabled=True,
        bin_count=10,
        subnet_hidden_dim=16,
        subnet_layers=2,
        loss="variance",
        training=dict(
            enabled=False,
            lr=1e-3,
            train_fraction=0.01,
            init_seed=None,
        ),
    )
)


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def direct_particle(mass=0.0, is_boson=True, temperature=1.0, n_dist=8, num_quad=32, **kwargs):
    """A LearnedParticle on the direct-params (condition_dim=0) head."""
    return LearnedParticle(
        condition_dim=0,
        mass=mass,
        is_boson=is_boson,
        temperature=temperature,
        dofs=1,
        generator_kwargs=dict(GEN_KWARGS, n_dist=n_dist, num_quad=num_quad),
        **kwargs,
    )


class ConstAmpCollision(CollisionTerm):
    """Constant positive amplitude `amp`; keeps the real get_Lambda (so equilibrium -> 0)."""

    amp = 1.0

    def get_amplitude(self, p):
        s = p[..., 0, 0]  # (Ns, N) shape carrier
        return self.amp * torch.ones_like(s), torch.zeros_like(s)


class PosLambdaCollision(ConstAmpCollision):
    """Force Lambda = +1 so integrand = det >= 0."""

    def get_Lambda(self, p, with_kappa=False):
        o = torch.ones(p.shape[:-2], dtype=p.dtype, device=p.device)  # (Ns, N)
        kappa = torch.zeros_like(o) if with_kappa else None
        return o, o, torch.zeros_like(o), kappa


class MockBath(Bath):
    """A real Bath whose process list is hand-built from `cls` (a class or a list of them), all
    sharing the same legs and all attributed to particle 0."""

    def __init__(
        self,
        particles,
        idxs_in=(0, 0),
        idxs_out=(0, 0),
        madnis=None,
        cls=ConstAmpCollision,
        allocate_dynamic=True,
    ):
        super().__init__(
            particles, mP=1e10, mass0=1.0, madnis=madnis, allocate_dynamic=allocate_dynamic
        )
        classes = cls if isinstance(cls, (list, tuple)) else [cls]
        procs = [c(idxs_in=idxs_in, idxs_out=idxs_out, particles=particles) for c in classes]
        self.process_list = procs
        self.process_list_by_particle = {0: procs}


# Lambda=+1 => integrand == det (a pure phase-space-volume estimator, proposal-independent in
# expectation -- the basis of the MadNIS unbiasedness tests)
madnis_bath = partial(MockBath, cls=PosLambdaCollision)
