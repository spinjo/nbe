"""Generic x-evolution machinery: ODE stepper, integrator schemes, step controllers, trajectory store.

No process physics (phi4 wiring lives in experiments/phi4/); everything is in y^2*f units end-to-end."""

from .controllers import FixedStep, PIController, StepController
from .schemes import (
    BDF2,
    CrankNicolson,
    FrozenSolution,
    ImplicitEuler,
    IntegratorScheme,
    SchemeInputs,
    SchemeTarget,
)
from .stepper import ErrorNorm, ODEStepper, PicardConfig
from .trajectory import ParameterTrajectory

__all__ = [
    "IntegratorScheme",
    "ImplicitEuler",
    "CrankNicolson",
    "BDF2",
    "FrozenSolution",
    "SchemeInputs",
    "SchemeTarget",
    "StepController",
    "FixedStep",
    "PIController",
    "ParameterTrajectory",
    "ODEStepper",
    "PicardConfig",
    "ErrorNorm",
]
