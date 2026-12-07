"""Shared doubles for the beans tests: a mock-process bath and the collision terms it drives."""

from functools import partial

import torch

from beans.bath import Bath, CollisionTerm, Reaction

# the full config, as the bath receives it from cfg.collision.madnis
MADNIS_CFG = dict(
    enabled=True,
    bin_count=10,
    subnet_hidden_dim=16,
    subnet_layers=2,
    training=dict(lr=1e-3, train_nsamples=2, init_seed=0),  # seeded: madspace inits unseeded
    backward=False,
)


class ConstAmpCollision(CollisionTerm):
    """A view at leg 0 with a constant positive amplitude amp; keeps the real statistical_factors
    (so equilibrium -> 0)."""

    amp = 1.0

    def get_amplitude(self, p):
        return self.amp * torch.ones_like(p[..., 0, 0])


class PosLambdaCollision(ConstAmpCollision):
    """Force Lambda = +1 so integrand = det >= 0."""

    def statistical_factors(self, fs, blocked):
        o = torch.ones_like(fs[0])  # (Ns, N)
        return o, o, torch.zeros_like(o), torch.zeros_like(o)


class MockBath(Bath):
    """A real Bath with one view per class of cls (a class or list), each at leg 0 of the reaction
    idxs_in -> idxs_out, all on particle 0."""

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
        for c in classes:
            self.add_term(0, c(Reaction(idxs_in, idxs_out, particles), particles))


# Lambda=+1 makes the integrand a pure phase-space volume, proposal-independent in expectation
madnis_bath = partial(MockBath, cls=PosLambdaCollision)
