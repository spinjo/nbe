"""beans.distributed: single-process no-op behavior of the scalar broadcast helpers."""

from beans.distributed import broadcast_floats


def test_broadcast_floats_single_process_noop():
    values = [1.0, 2.0, 3.0]
    out = broadcast_floats(values)
    assert out == values
    assert out is not values  # returns a new list, not the same object
