"""The EquilibriumParticle pins the y-shape to the equilibrium form, leaving only (T, mu) free.
A boson with mu>0 makes the Bose moment series diverge, so the constructor guards against it."""

import pytest

from beans.particle import EquilibriumParticle


def test_boson_chem_pot_above_zero_is_rejected():
    """mu>0 diverges the Bose moment series; construction must reject it."""
    with pytest.raises(AssertionError):
        EquilibriumParticle(mass=1.0, is_boson=True, temperature=1.0, chem_pot=0.5, dofs=1)
