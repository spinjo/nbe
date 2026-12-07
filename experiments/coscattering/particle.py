"""A state of the triplet psi as a bath object."""

import torch

from beans.particle import EquilibriumParticle


class PsiState(EquilibriumParticle):
    """One state of a split psi at the bath T: its own mass, and psi's mu read off psi's head (no gradient)."""

    def __init__(self, psi, **kwargs):
        super().__init__(**kwargs)
        self._psi = (psi,)  # a tuple, so psi is not a submodule

    @torch.no_grad()
    def get_chemical_potential(self):
        psi = self._psi[0]
        mass, T = psi.constants_at(self.logx, self.condition)
        return psi._T_mu_from_params(psi.net(self.condition), mass, T)[1]
