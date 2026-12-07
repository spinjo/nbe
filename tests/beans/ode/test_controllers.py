"""The PI step-size controller."""

import pytest

from beans.ode import PIController


def _result(converged, err):
    return {"converged": converged, "err": err}


@pytest.mark.parametrize(("converged", "err", "expected"), [(False, 1.0, 0.02), (True, 1e-9, 0.3)])
def test_pi_shrinks_above_tol_and_grows_capped_below(converged, err, expected):
    """An err above tol shrinks the step to rho_min; one far below grows it by rho_grow only."""
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5, rho_min=0.1, rho_grow=1.5)
    assert c.next_dlogx(_result(converged, err)) == pytest.approx(expected)
