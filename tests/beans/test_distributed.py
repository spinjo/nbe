"""experiments.distributed: single-process no-op behavior of the scalar broadcast helpers."""

from experiments.distributed import broadcast_float, broadcast_floats


def test_broadcast_float_single_process_noop():
    assert broadcast_float(3.5) == 3.5
    assert broadcast_float(0.0) == 0.0


def test_broadcast_floats_single_process_noop():
    values = [1.0, 2.0, 3.0]
    out = broadcast_floats(values)
    assert out == values
    assert out is not values  # returns a new list, not the same object
