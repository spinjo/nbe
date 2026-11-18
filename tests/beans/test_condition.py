"""ConditionPrior and its LogAxis / LinearAxis condition channels."""

import pytest
import torch

from beans.condition import ConditionPrior, LinearAxis, LogAxis


def test_axes_are_read_by_name():
    """value() reads each axis from its own column by name."""
    torch.manual_seed(0)
    prior = ConditionPrior(mass=LogAxis(0.5), r=LinearAxis(2.01, 2.7))
    assert prior.dim == 2 and prior.sample(1000).shape == (1000, 2)
    two = torch.tensor([[-1.0, 1.0], [0.5, -1.0]])
    assert prior.value("r", two).tolist() == pytest.approx([2.7, 2.01])
    assert torch.equal(
        prior.value("mass", two), ConditionPrior(mass=LogAxis(0.5)).value("mass", two)
    )
