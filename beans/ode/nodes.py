"""Frozen previous-solution snapshot for multistep integrator history (BDF2, CrankNicolson)."""

from collections import namedtuple

# params: theta-dependent; consts: theta-independent
FrozenSolution = namedtuple("FrozenSolution", ["params", "consts"])
