"""Natural-gradient (Gauss-Newton) machinery: the optimizer, its per-sample Jacobian, the pin
channel (`pins`) with its moment target (`moments`) and the shared regularized solvers."""

from .jacobian import PerSampleJacobian
from .optimizer import NaturalGradientOptimizer
from .solvers import (
    AssembledSVDSolver,
    GramEighSolver,
    NaiveEighSolver,
)

__all__ = [
    "PerSampleJacobian",
    "NaturalGradientOptimizer",
    "AssembledSVDSolver",
    "GramEighSolver",
    "NaiveEighSolver",
]
