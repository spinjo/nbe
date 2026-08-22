"""make_scheme / make_controller / build_stepper wiring from cfg (integrator, step control, pins)."""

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
    BDF2,
    CrankNicolson,
    FixedStep,
    ImplicitEuler,
    PIController,
)
from experiments import stepper_factory
from experiments.stepper_factory import make_controller, make_scheme

CONFIG_DIR = str(Path(__file__).resolve().parents[3] / "config")


def _cfg(integrator, step_control="fixed"):
    return OmegaConf.create(
        {
            "evolution": {
                "integrator": integrator,
                "step_control": step_control,
                "dlogx": 0.1,
                "dlogx_min": 0.01,
                "dlogx_max": 0.5,
                "logx_tail": None,
                "dlogx_max_tail": None,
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


def test_build_stepper_wires_every_pin_knob():
    """Every training.pin_* key must reach Pins. A knob the config declares but build_stepper drops
    is a silent no-op -- it keeps Pins' own default, so nothing fails and the override does nothing
    (pin_cfl was exactly that). Composes the real config so a new knob is caught on either side."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="phi4_1")

    captured = {}

    def _stub(*args, **kwargs):
        captured.update(kwargs)

    optimizer = NaturalGradientOptimizer.__new__(NaturalGradientOptimizer)  # isinstance gate only
    with mock.patch.object(stepper_factory, "ODEStepper", _stub):
        stepper_factory.build_stepper(
            cfg, [], None, optimizer, None, condition0=None, telemetry=None
        )

    pins = captured["pins"]
    # on_exit is the one pin knob under picard: it is Picard-EXIT policy, not a solve knob
    assert pins["on_exit"] == cfg.picard.pin_on_exit
    assert set(pins) - {"on_exit"} == {
        k[len("pin_") :] for k in cfg.training if k.startswith("pin_")
    }
    for name, value in pins.items():
        if name != "on_exit":
            assert value == cfg.training[f"pin_{name}"], f"pin_{name} wired to the wrong value"
    assert set(pins) <= set(inspect.signature(Pins.__init__).parameters)


def test_tail_ceiling_is_wired_onto_the_controller():
    cfg = _cfg("crank_nicolson", "pi")
    ctrl = make_controller(cfg, CrankNicolson())
    assert ctrl.ceiling(10.0) == 0.5  # off by default
    cfg.evolution.logx_tail, cfg.evolution.dlogx_max_tail = 2.0, 0.05
    ctrl = make_controller(cfg, CrankNicolson())
    assert ctrl.ceiling(1.99) == 0.5 and ctrl.ceiling(2.0) == 0.05
