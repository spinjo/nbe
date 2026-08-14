"""make_scheme / make_controller wiring from cfg.evolution (the integrator + step-control selection)."""

import pytest
from omegaconf import OmegaConf

from beans.ode import (
    BDF2,
    CrankNicolson,
    FixedStep,
    ImplicitEuler,
    PIController,
)
from experiments.utils import make_controller, make_scheme


def _cfg(integrator, step_control="fixed"):
    return OmegaConf.create(
        {
            "evolution": {
                "integrator": integrator,
                "step_control": step_control,
                "dlogx": 0.1,
                "dlogx_min": 0.01,
                "dlogx_max": 0.5,
                "pi": {
                    "tol": 1e-3,
                    "beta": 0.9,
                    "kI": 0.7,
                    "kP": 0.4,
                    "rho_min": 0.5,
                    "rho_grow": 1.5,
                    "dlogx_floor": None,
                    "err_floor": 0.0,
                },
            }
        }
    )


def test_make_scheme_resolves_all_integrators():
    assert isinstance(make_scheme(_cfg("implicit_euler")), ImplicitEuler)
    assert isinstance(make_scheme(_cfg("crank_nicolson")), CrankNicolson)
    assert isinstance(make_scheme(_cfg("bdf2")), BDF2)


def test_unknown_integrator_raises():
    with pytest.raises(NotImplementedError, match="not implemented"):
        make_scheme(_cfg("explicit_euler"))


def test_pi_needs_embedded_error():
    # implicit_euler has no embedded estimate -> pi rejected; bdf2 does -> pi accepted
    with pytest.raises(ValueError, match="embedded error"):
        make_controller(_cfg("implicit_euler", "pi"), ImplicitEuler())
    ctrl = make_controller(_cfg("bdf2", "pi"), BDF2())
    # p is the order of the ESTIMATE (err ~ h^(p+1)), not BDF2's own order: err differences a
    # 2nd-order corrector against a 1st-order extrapolation, so it is O(h^2)
    assert isinstance(ctrl, PIController) and ctrl.p == BDF2.error_order == 1


def test_fixed_controller_for_implicit():
    assert isinstance(make_controller(_cfg("implicit_euler", "fixed"), ImplicitEuler()), FixedStep)
