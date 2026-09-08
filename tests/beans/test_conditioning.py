import pytest
import torch

from beans.conditioning import ConditionPrior, LinearAxis, LogAxis


def test_prior_without_axes_is_inert():
    """The unconditional path must cost nothing and change nothing: no condition channel, an empty
    (n, 0) draw, a single-row grid, and -- decisively for run reproducibility -- no RNG use."""
    prior = ConditionPrior()
    assert prior.dim == 0
    assert prior.sample(7).shape == (7, 0)
    assert prior.zeros().shape == (1, 0)
    assert prior.eval_grid(5).shape == (1, 0)  # a single control point: condition0
    state = torch.random.get_rng_state()
    prior.sample(10_000)
    assert torch.equal(state, torch.random.get_rng_state())


def test_a_none_axis_is_dropped_at_construction():
    """One way to turn an axis off, so no branch downstream has to ask; a degenerate LogAxis is a
    loud error rather than a silent drop."""
    prior = ConditionPrior(coupling=None, mass=None)
    assert prior.dim == 0 and "coupling" not in prior
    assert prior.sample(7).shape == (7, 0)
    with pytest.raises(AssertionError, match="half-width in decades"):
        LogAxis(0.0)


def test_log_axis_spans_the_configured_decades():
    """A LogAxis(h) draws c in [-1, 1] and maps it onto a factor spanning h decades either way."""
    prior = ConditionPrior(mass=LogAxis(1.5))
    assert prior.dim == 1 and "mass" in prior
    c = prior.sample(20_000)
    assert c.shape == (20_000, 1)
    assert float(c.min()) >= -1.0 and float(c.max()) <= 1.0
    s = prior.value("mass", c)
    assert float(s.log10().min()) >= -1.5 and float(s.log10().max()) <= 1.5
    # uniform in log10 of the factor, so its mean sits at 0 to MC precision
    assert abs(float(s.log10().mean())) < 0.05
    with pytest.raises(AssertionError, match="no condition axis"):
        prior.value("r", c)


def test_gate_grid_covers_the_endpoints():
    """The gate grid runs from -1 to +1 inclusive and hits the reference point for odd counts."""
    prior = ConditionPrior(mass=LogAxis(1.0))
    g = prior.gate_grid(5)
    assert g.shape == (5, 1)
    assert float(g[0]) == -1.0 and float(g[-1]) == 1.0
    assert float(g[2]) == 0.0  # odd grids contain the reference control point exactly
    assert torch.allclose(prior.value("mass", g), torch.tensor([0.1, 10**-0.5, 1.0, 10**0.5, 10.0]))


def test_log_eval_grid_drops_the_endpoints_but_keeps_the_reference_point():
    """A log axis reports strictly inside the prior -- the endpoints are its least-supported control
    points. Still symmetric, still evenly spaced, still exactly through c=0 for odd n."""
    prior = ConditionPrior(mass=LogAxis(1.0))
    g = prior.eval_grid(5)
    assert g.shape == (5, 1)
    assert torch.allclose(g.reshape(-1), torch.tensor([-2 / 3, -1 / 3, 0.0, 1 / 3, 2 / 3]))
    assert float(g[2]) == 0.0
    # evenly spaced on the same lattice the endpoint-inclusive grid of n+2 points would use
    assert torch.allclose(g.reshape(-1), prior.gate_grid(7).reshape(-1)[1:-1])
    # the n<2 shortcut is shared, so the spacing choice must not change it
    assert float(prior.eval_grid(1)) == 0.0


def test_linear_axis_maps_onto_the_bounds():
    """A LinearAxis maps the unit interval onto [lo, hi] and rejects a degenerate range."""
    prior = ConditionPrior(r=LinearAxis(2.01, 2.7))
    c = prior.sample(10_000)
    assert c.shape == (10_000, 1)
    v = prior.value("r", c)
    assert float(v.min()) >= 2.01 and float(v.max()) <= 2.7
    assert abs(float(v.mean()) - 2.355) < 0.01
    # a linear axis keeps the endpoints on both grids: its anchors sit at the bounds
    for g in (prior.eval_grid(3), prior.gate_grid(3)):
        assert prior.value("r", g).tolist() == pytest.approx([2.01, 2.355, 2.7])
    with pytest.raises(AssertionError, match="hi > lo"):
        LinearAxis(2.7, 2.7)


def test_axes_are_sampled_independently_and_read_by_name():
    """Axes are independent continuous draws, and reading by name keeps a value() call off the wrong
    column."""
    torch.manual_seed(0)
    prior = ConditionPrior(mass=LogAxis(0.5), r=LinearAxis(2.01, 2.7))
    assert prior.dim == 2
    c = prior.sample(1000)
    assert c.shape == (1000, 2)
    assert torch.unique(c[:, 0]).shape[0] == 1000
    assert torch.unique(c[:, 1]).shape[0] == 1000
    two = torch.tensor([[-1.0, 1.0], [0.5, -1.0]])
    assert prior.value("r", two).tolist() == pytest.approx([2.7, 2.01])
    assert torch.equal(
        prior.value("mass", two), ConditionPrior(mass=LogAxis(0.5)).value("mass", two)
    )


def test_grid_is_the_first_axis_major_meshgrid():
    """A multi-axis grid is the meshgrid with the first axis varying slowest."""
    prior = ConditionPrior(mass=LogAxis(0.5), r=LinearAxis(2.0, 3.0))
    g = prior.eval_grid({"mass": 3, "r": 2})
    assert g.shape == (6, 2)
    m = ConditionPrior(mass=LogAxis(0.5)).eval_grid(3).reshape(-1)
    assert torch.equal(g[:, 0], m.repeat_interleave(2))  # the first axis varies slowest
    assert torch.equal(g[:, 1], torch.tensor([-1.0, 1.0]).repeat(3))
    assert torch.equal(prior.eval_grid(3), prior.eval_grid({"mass": 3, "r": 3}))  # scalar broadcast
    # the gate spans every axis's bounds, so only the log axis's interior policy separates them
    gate = prior.gate_grid({"mass": 3, "r": 2})
    assert torch.equal(gate[:, 1], g[:, 1]) and not torch.equal(gate[:, 0], g[:, 0])
    assert gate[:, 0].abs().max() == 1.0
    # a count dict may carry axes this prior does not have
    assert torch.equal(ConditionPrior(mass=LogAxis(0.5)).eval_grid({"mass": 3, "r": 9}), m[:, None])
