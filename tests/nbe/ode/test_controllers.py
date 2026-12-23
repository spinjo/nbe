"""The PI step-size controller."""

import pytest

from nbe.ode import PIController


@pytest.mark.parametrize(("converged", "err", "expected"), [(False, 1e3, 0.1), (True, 1e-9, 0.3)])
def test_pi_shrinks_above_tol_and_grows_capped_below(converged, err, expected):
    """An err far above tol halves the step (rho_min); one far below grows it by rho_grow only."""
    c = PIController(dlogx_floor=0.01, dlogx_max=0.5, rho_grow=1.5)
    c.dlogx = 0.2
    assert c.next_dlogx({"converged": converged, "err": err}) == pytest.approx(expected)
