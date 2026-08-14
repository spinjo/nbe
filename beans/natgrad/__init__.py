"""Natural-gradient (Gauss-Newton) machinery for beans: the distribution-function optimizer
(NaturalGradientOptimizer + PerSampleJacobian + the pins.Pins n/E channel), the shared regularized
solvers, and the online MadNIS flow trainer (FlowTrainer + FlowScoreJacobian + the
flow_mirror.FlowMirror it differentiates, conditioned by flow_condition).
"""

from .flow_trainer import FlowScoreJacobian, FlowTrainer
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
    "FlowScoreJacobian",
    "FlowTrainer",
]
