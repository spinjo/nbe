"""Natural-gradient (Gauss-Newton) machinery: the optimizer, its per-sample Jacobian, the pin
channel (`pins`) and the shared regularized solvers."""

from .jacobian import PerSampleJacobian
from .optimizer import NaturalGradientOptimizer
from .solvers import (
    AssembledSVDSolver,
    GradientSolver,
    GramEighSolver,
    NaiveEighSolver,
    TruncatedSVDSolver,
)

__all__ = [
    "PerSampleJacobian",
    "NaturalGradientOptimizer",
    "AssembledSVDSolver",
    "GradientSolver",
    "GramEighSolver",
    "NaiveEighSolver",
    "TruncatedSVDSolver",
]
