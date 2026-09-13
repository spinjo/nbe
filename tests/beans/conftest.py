"""Shared doubles for the beans tests: a mock-process bath and the collision terms it drives."""

from functools import partial

import pytest
import torch

from beans.bath import Bath, CollisionTerm

# the full config, as the bath receives it from cfg.collision.madnis
MADNIS_CFG = dict(
    enabled=True,
    bin_count=10,
    subnet_hidden_dim=16,
    subnet_layers=2,
    training=dict(lr=1e-3, train_nsamples=2, init_seed=None),
)


@pytest.fixture(autouse=True)
def _fp64():
    # the Gauss-Newton solve's conditioning needs it; tests/conftest.py restores the caller's dtype
    torch.set_default_dtype(torch.float64)


class ConstAmpCollision(CollisionTerm):
    """Constant positive amplitude amp; keeps the real get_Lambda (so equilibrium -> 0)."""

    amp = 1.0

    def get_amplitude(self, p):
        s = p[..., 0, 0]  # (Ns, N) shape carrier
        return self.amp * torch.ones_like(s)


class PosLambdaCollision(ConstAmpCollision):
    """Force Lambda = +1 so integrand = det >= 0."""

    def get_Lambda(self, p):
        o = torch.ones(p.shape[:-2], dtype=p.dtype, device=p.device)  # (Ns, N)
        return o, o, torch.zeros_like(o), torch.zeros_like(o)


class MockBath(Bath):
    """A real Bath whose process list is hand-built from cls (a class or a list of them), all
    sharing the same legs and all attributed to particle 0."""

    def __init__(
        self,
        particles,
        idxs_in=(0, 0),
        idxs_out=(0, 0),
        madnis=None,
        cls=ConstAmpCollision,
    ):
        super().__init__(particles, mP=1e10, mass0=1.0, madnis=madnis)
        classes = cls if isinstance(cls, (list, tuple)) else [cls]
        procs = [c(idxs_in=idxs_in, idxs_out=idxs_out, particles=particles) for c in classes]
        self.process_list = procs
        self.process_list_by_particle = {0: procs}


# Lambda=+1 => integrand == det (a pure phase-space-volume estimator, proposal-independent in
# expectation -- the basis of the MadNIS unbiasedness tests)
madnis_bath = partial(MockBath, cls=PosLambdaCollision)
