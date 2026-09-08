"""make_scheme / make_controller / build_stepper wiring from cfg: integrator, step control, pins."""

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
    """Every integrator name in cfg resolves to its scheme."""
    assert isinstance(make_scheme(_cfg("implicit_euler")), ImplicitEuler)
    assert isinstance(make_scheme(_cfg("crank_nicolson")), CrankNicolson)
    assert isinstance(make_scheme(_cfg("bdf2")), BDF2)


def test_unknown_integrator_raises():
    """An unknown integrator name is refused rather than silently defaulted."""
    with pytest.raises(NotImplementedError, match="not implemented"):
        make_scheme(_cfg("explicit_euler"))


def test_step_control_selects_the_controller():
    """step_control picks the controller, and pi is refused on a scheme with no embedded error."""
    with pytest.raises(ValueError, match="embedded error"):
        make_controller(_cfg("implicit_euler", "pi"), ImplicitEuler())
    assert isinstance(make_controller(_cfg("bdf2", "pi"), BDF2()), PIController)
    assert isinstance(make_controller(_cfg("implicit_euler", "fixed"), ImplicitEuler()), FixedStep)


def test_build_stepper_wires_every_pin_knob():
    """Every training.pin_* key is a knob Pins accepts, and pin_on_exit is not one of them."""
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
    # pin_on_exit is Picard-exit policy, so it goes to the stepper rather than to Pins
    assert captured["pin_on_exit"] == cfg.picard.pin_on_exit
    assert pins and set(pins) <= set(inspect.signature(Pins.__init__).parameters)


def test_tail_ceiling_is_wired_onto_the_controller():
    """The tail cap reaches the controller only when cfg sets logx_tail."""
    cfg = _cfg("crank_nicolson", "pi")
    ctrl = make_controller(cfg, CrankNicolson())
    assert (ctrl.logx_tail, ctrl.dlogx_max_tail) == (None, None)
    cfg.evolution.logx_tail, cfg.evolution.dlogx_max_tail = 2.0, 0.05
    ctrl = make_controller(cfg, CrankNicolson())
    assert (ctrl.logx_tail, ctrl.dlogx_max_tail) == (2.0, 0.05)


def test_build_stepper_refuses_a_picard_with_no_reachable_accept():
    """Disarming both chi2_acc and eta_plateau leaves the march no way to accept a step."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="neff_nomix")
    assert stepper_factory._checked_picard(cfg).has_accept  # the shipped defaults are fine
    cfg.picard.chi2_acc = None
    cfg.picard.eta_plateau = None
    with pytest.raises(ValueError, match="no reachable accept criterion"):
        stepper_factory._checked_picard(cfg)
    cfg.picard.cap_commits = True  # the max-iters exit now commits, so the march can advance
    assert stepper_factory._checked_picard(cfg).has_accept
