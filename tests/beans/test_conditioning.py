import pytest
import torch

from beans.conditioning import (
    ConditionPrior,
    LinearAxis,
    LogAxis,
    condition_groups,
    group_sum,
    stratum_columns,
)


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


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
    """One way to turn an axis off, so no branch downstream has to ask -- and a degenerate LogAxis is
    a loud error rather than a silent drop."""
    prior = ConditionPrior(coupling=None, mass=None)
    assert prior.dim == 0 and "coupling" not in prior
    assert prior.sample(7).shape == (7, 0)
    with pytest.raises(AssertionError, match="half-width in decades"):
        LogAxis(0.0)


def test_log_axis_spans_the_configured_decades():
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


def test_discrete_support_deals_balanced_rows_on_the_eval_grid():
    """support>0: sample() must land exactly on the eval grid with balanced per-point counts, so
    every control point is a stratum for the per-point flux ratio and meters."""
    torch.manual_seed(0)
    prior = ConditionPrior(mass=LogAxis(0.5, support=5))
    c = prior.sample(23)
    assert c.shape == (23, 1)
    vals, counts = torch.unique(c, return_counts=True)
    assert torch.allclose(vals, prior.eval_grid(5).reshape(-1))
    assert counts.max() - counts.min() <= 1  # balanced deal, remainder spread by the shuffle
    assert prior.stratified
    # a discrete axis is gated where it is drawn, a continuous one at its bounds
    assert torch.equal(prior.gate_grid(5), prior.eval_grid(5))
    assert ConditionPrior(mass=LogAxis(0.5)).sample(7).shape == (7, 1)


def test_linear_axis_maps_onto_the_bounds():
    prior = ConditionPrior(r=LinearAxis(2.01, 2.7))
    c = prior.sample(10_000)
    assert c.shape == (10_000, 1)
    v = prior.value("r", c)
    assert float(v.min()) >= 2.01 and float(v.max()) <= 2.7
    assert abs(float(v.mean()) - 2.355) < 0.01
    # a linear axis keeps the endpoints on BOTH grids: its anchors sit AT the bounds
    for g in (prior.eval_grid(3), prior.gate_grid(3)):
        assert prior.value("r", g).tolist() == pytest.approx([2.01, 2.355, 2.7])
    with pytest.raises(AssertionError, match="hi > lo"):
        LinearAxis(2.7, 2.7)


def test_linear_axis_support_deals_onto_the_eval_grid():
    """support>0 makes the r draw land EXACTLY on its eval points, so rows coincide across both
    columns and the flux gets a product stratum instead of one row."""
    torch.manual_seed(0)
    prior = ConditionPrior(r=LinearAxis(2.01, 2.7, support=3))
    c = prior.sample(31)
    vals, counts = torch.unique(c, return_counts=True)
    assert torch.allclose(vals, prior.eval_grid(3).reshape(-1))
    assert counts.max() - counts.min() <= 1
    assert prior.value("r", c).unique().tolist() == pytest.approx([2.01, 2.355, 2.7])
    assert torch.unique(ConditionPrior(r=LinearAxis(2.01, 2.7)).sample(64)).shape[0] == 64


def test_axes_are_sampled_independently_and_read_by_name():
    """The mass axis keeps its balanced discrete deal, r stays a continuous iid draw -- the flux
    strata come from the mass column while r varies freely within each. Reading by name is what
    keeps a value() call off the wrong column (the em2d r-label bug)."""
    torch.manual_seed(0)
    prior = ConditionPrior(mass=LogAxis(0.5, support=5), r=LinearAxis(2.01, 2.7))
    assert prior.dim == 2
    c = prior.sample(1000)
    assert c.shape == (1000, 2)
    vals, counts = torch.unique(c[:, 0], return_counts=True)
    assert vals.shape[0] == 5 and counts.max() - counts.min() <= 1
    assert torch.unique(c[:, 1]).shape[0] == 1000  # continuous: no repeats
    two = torch.tensor([[-1.0, 1.0], [0.5, -1.0]])
    assert prior.value("r", two).tolist() == pytest.approx([2.7, 2.01])
    assert torch.equal(
        prior.value("mass", two), ConditionPrior(mass=LogAxis(0.5)).value("mass", two)
    )


def test_grid_is_the_first_axis_major_meshgrid():
    prior = ConditionPrior(mass=LogAxis(0.5, support=3), r=LinearAxis(2.0, 3.0))
    g = prior.eval_grid({"mass": 3, "r": 2})
    assert g.shape == (6, 2)
    m = ConditionPrior(mass=LogAxis(0.5)).eval_grid(3).reshape(-1)
    assert torch.equal(g[:, 0], m.repeat_interleave(2))  # the first axis varies slowest
    assert torch.equal(g[:, 1], torch.tensor([-1.0, 1.0]).repeat(3))
    assert torch.equal(prior.eval_grid(3), prior.eval_grid({"mass": 3, "r": 3}))  # scalar broadcast
    # the gate spans the continuous r fully and keeps the discrete mass on its eval points
    assert torch.equal(prior.gate_grid({"mass": 3, "r": 2}), g)
    # a count dict may carry axes this prior does not have
    assert torch.equal(ConditionPrior(mass=LogAxis(0.5)).eval_grid({"mass": 3, "r": 9}), m[:, None])


def test_condition_groups_recovers_the_strata_of_a_discrete_prior():
    """The grouping that replaced the global Legendre basis: rows sharing a control point EXACTLY on
    every column form one stratum, and the inverse indices address them."""
    torch.manual_seed(0)
    c = ConditionPrior(mass=LogAxis(0.5, support=4)).sample(40)
    inv, n_groups = condition_groups(c)
    assert n_groups == 4 and inv.shape == (40,)
    for k in range(n_groups):
        assert torch.unique(c[inv == k], dim=0).shape[0] == 1  # one control point per stratum
    # keyed on the FULL row by default, so a discrete x continuous product is NOT stratified
    prod = ConditionPrior(mass=LogAxis(0.5, support=4), r=LinearAxis(2.01, 2.7))
    assert condition_groups(prod.sample(40)) is None
    assert not prod.stratified  # one continuous column makes every drawn row unique
    both = ConditionPrior(mass=LogAxis(0.5, support=4), r=LinearAxis(2.01, 2.7, support=3))
    assert both.stratified


def test_condition_groups_declines_a_continuous_prior_and_an_empty_condition():
    """min_rows is what separates a stratification from a per-row split: a continuous draw gives one
    row per point, which is no grouping at all. min_rows=1 accepts it anyway (the flux does, and
    warns), and a condition-free march has nothing to group."""
    torch.manual_seed(0)
    c = ConditionPrior(mass=LogAxis(0.5)).sample(64)
    assert condition_groups(c) is None  # default min_rows=2: one row per point is not a stratum
    inv, n_groups = condition_groups(c, min_rows=1)
    assert n_groups == 64 and inv.shape == (64,)
    assert condition_groups(torch.zeros(8, 0)) is None  # no condition channel
    single = ConditionPrior(mass=LogAxis(0.5, support=1)).sample(8)
    assert condition_groups(single) is None  # a single point
    assert condition_groups(None) is None


def test_gate_grid_pins_a_discrete_axis_to_its_support():
    """The gate must validate where the march DRAWS. A coarse `continuous_points` is for the
    continuous axes only -- applying it to a discrete one gates masses the prior never samples,
    which is what a 975-point money-plot scan asks for when it shrinks the gate."""
    prior = ConditionPrior(mass=LogAxis(0.7, support=9), r=LinearAxis(2.01, 2.7))
    counts = {"mass": 39, "r": 25}
    g = prior.gate_grid(counts, 5)
    assert g.shape == (45, 2)  # the discrete mass stays on its 9 points, r drops to 5
    assert prior.gate_grid(counts).shape == (9 * 25, 2)  # null -> the eval count
    drawn = torch.unique(prior.sample(4000)[:, 0])
    assert torch.equal(torch.unique(g[:, 0]), drawn)  # every gate mass is a sampled mass
    # a fully continuous prior has no support to pin to, so the count reaches both axes
    cont = ConditionPrior(mass=LogAxis(0.7), r=LinearAxis(2.01, 2.7))
    assert cont.gate_grid(counts, 5).shape == (25, 2)


def test_stratum_columns_buys_the_axes_the_batch_can_afford():
    """Which columns a ratio estimator may key on: a continuous axis costs one stratum per row, so
    it is dropped and its axis is prior-averaged instead of shattering the strata. Coarsest first,
    and the budget is the PRODUCT over the kept axes."""
    torch.manual_seed(0)
    n = 400
    mass = ConditionPrior(mass=LogAxis(0.5, support=4)).sample(n)
    r = ConditionPrior(r=LinearAxis(2.01, 2.7)).sample(n)
    r3 = ConditionPrior(r=LinearAxis(2.01, 2.7, support=3)).sample(n)
    assert stratum_columns(torch.cat([mass, r], dim=-1), 4) == (0,)  # continuous r dropped
    assert stratum_columns(torch.cat([mass, r3], dim=-1), 4) == (0, 1)  # 12 strata, 33 rows each
    assert stratum_columns(torch.cat([mass, r3], dim=-1), 40) == (1,)  # coarsest axis first
    assert stratum_columns(torch.cat([r, r], dim=-1), 4) == ()  # nothing affordable
    assert stratum_columns(torch.zeros(8, 0), 4) == ()
    assert stratum_columns(None, 4) == ()
    # the key really is restricted to those columns
    inv, n_groups = condition_groups(torch.cat([mass, r], dim=-1), min_rows=1, columns=(0,))
    assert n_groups == 4 and torch.bincount(inv).tolist() == [n // 4] * 4


def test_group_sum_matches_index_add_and_is_order_stable():
    """The stratum sum must not depend on accumulation order: an ulp there flips the Picard exit
    comparison, so two otherwise identical marches accept different iterates and diverge."""
    torch.manual_seed(0)
    n, n_groups = 2000, 9
    v = torch.randn(n, dtype=torch.float64)
    inv = torch.randint(0, n_groups, (n,))
    got = group_sum(v, inv, n_groups)
    assert torch.allclose(got, v.new_zeros(n_groups).index_add_(0, inv, v))
    assert got.shape == (n_groups,)
    # the contract is REPEAT-call bit-identity: the reduction order follows the shape, not a race
    # between atomics. (Reordering the rows genuinely reorders the sum -- that is not claimed.)
    assert all(torch.equal(got, group_sum(v, inv, n_groups)) for _ in range(50))
    # empty strata contribute exactly zero, and one stratum degenerates to the total
    assert group_sum(v, inv.new_zeros(n), 3).tolist() == [v.sum().item(), 0.0, 0.0]
