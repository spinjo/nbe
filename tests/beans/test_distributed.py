"""beans.distributed: single-process no-op behavior of the scalar broadcast helper."""

import torch

from beans.distributed import broadcast_list


def test_broadcast_list_single_process_noop():
    values = [1.0, 2.0, 3.0]
    out = broadcast_list(values, torch.device("cpu"))
    assert out == values
    assert out is not values  # returns a new list, not the same object
