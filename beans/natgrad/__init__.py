"""Natural-gradient (Gauss-Newton) optimizer for beans."""

from .flow_trainer import FlowScoreJacobian, FlowTrainer
from .jacobian import PerSampleJacobian
from .moments import MomentChannel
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
    "MomentChannel",
    "NaturalGradientOptimizer",
    "AssembledSVDSolver",
    "GradientSolver",
    "GramEighSolver",
    "NaiveEighSolver",
    "TruncatedSVDSolver",
    "FlowScoreJacobian",
    "FlowTrainer",
]
