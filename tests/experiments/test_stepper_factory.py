"""make_controller / build_stepper wiring from cfg: step control and pins."""

import inspect
from pathlib import Path
from unittest import mock

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from beans.natgrad import NaturalGradientOptimizer
from beans.natgrad.pins import Pins
from beans.ode import (
    FixedStep,
    IntegratorScheme,
    PIController,
)
from experiments import stepper_factory
from experiments.stepper_factory import make_controller

CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "config")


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


def test_step_control_selects_the_controller():
    """step_control picks the controller, and pi is refused on a scheme with no embedded error."""
    with pytest.raises(ValueError, match="embedded error"):
        make_controller(_cfg("implicit_euler", "pi"), IntegratorScheme("implicit_euler"))
    assert isinstance(make_controller(_cfg("bdf2", "pi"), IntegratorScheme("bdf2")), PIController)
    assert isinstance(
        make_controller(_cfg("implicit_euler", "fixed"), IntegratorScheme("implicit_euler")),
        FixedStep,
    )


def test_build_stepper_wires_every_pin_knob():
    """Every training.pin_* key is a knob Pins accepts."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="phi4_1")

    pin_knobs = {}

    def _pins(*args, **kwargs):
        pin_knobs.update(kwargs)

    optimizer = NaturalGradientOptimizer.__new__(NaturalGradientOptimizer)  # isinstance gate only
    with (
        mock.patch.object(stepper_factory, "ODEStepper", lambda *args, **kwargs: None),
        mock.patch.object(stepper_factory, "Pins", _pins),
    ):
        stepper_factory.build_stepper(
            cfg, [], None, optimizer, None, condition0=None, telemetry=None
        )

    assert pin_knobs and set(pin_knobs) <= set(inspect.signature(Pins.__init__).parameters)
