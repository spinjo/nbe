"""Natural-gradient (Gauss-Newton) machinery for beans: the distribution-function optimizer
(NaturalGradientOptimizer + PerSampleJacobian + the pins.Pins n/E channel) and the shared
regularized solvers.
"""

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
