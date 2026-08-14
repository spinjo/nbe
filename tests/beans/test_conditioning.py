import pytest
import torch

from beans.conditioning import LogUniformRho, ProductRho, UniformRho, rho_groups


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def test_disabled_prior_is_inert():
    """width=0 must cost nothing and change nothing: no rho channel, unit rate factor, an empty
    (n, 0) draw, and -- decisively for run reproducibility -- no RNG consumption."""
    prior = LogUniformRho(0.0)
    assert prior.num_rho == 0 and prior.enabled is False
    assert prior.sample(7).shape == (7, 0)
    assert prior.scale(torch.zeros(7, 0)) == 1.0
    assert prior.grid(5).shape == (1, 0)  # a single control point: the historic rho0
    state = torch.random.get_rng_state()
    prior.sample(10_000)
    assert torch.equal(state, torch.random.get_rng_state())


def test_enabled_prior_spans_the_configured_decades():
    prior = LogUniformRho(1.5)
    assert prior.num_rho == 1 and prior.enabled is True
    rho = prior.sample(20_000)
    assert rho.shape == (20_000, 1)
    assert float(rho.min()) >= -1.0 and float(rho.max()) <= 1.0
    s = prior.scale(rho)
    assert float(s.log10().min()) >= -1.5 and float(s.log10().max()) <= 1.5
    # uniform in log10(scale), so the mean of log10(s) sits at 0 to MC precision
    assert abs(float(s.log10().mean())) < 0.05


def test_scale_and_rho_round_trip():
    prior = LogUniformRho(2.0)
    rho = prior.sample(64)
    assert torch.allclose(prior.rho_of_scale(prior.scale(rho)), rho, atol=1e-12)


def test_grid_covers_the_endpoints():
    prior = LogUniformRho(1.0)
    g = prior.grid(5)
    assert g.shape == (5, 1)
    assert float(g[0]) == -1.0 and float(g[-1]) == 1.0
    assert float(g[2]) == 0.0  # odd grids contain the reference control point exactly
    assert torch.allclose(prior.scale(g), torch.tensor([0.1, 10**-0.5, 1.0, 10**0.5, 10.0]))


def test_interior_grid_drops_the_endpoints_but_keeps_the_reference_point():
    """interior=True reports strictly inside the prior -- the endpoints are its least-supported
    control points. Still symmetric, still evenly spaced, still exactly through rho=0 for odd n."""
    prior = LogUniformRho(1.0)
    g = prior.grid(5, interior=True)
    assert g.shape == (5, 1)
    assert torch.allclose(g.reshape(-1), torch.tensor([-2 / 3, -1 / 3, 0.0, 1 / 3, 2 / 3]))
    assert float(g[2]) == 0.0
    # evenly spaced on the same lattice the endpoint-inclusive grid of n+2 points would use
    full = prior.grid(7)
    assert torch.allclose(g.reshape(-1), full.reshape(-1)[1:-1])


def test_interior_grid_degenerate_cases_match_the_full_grid():
    """The n<2 and disabled-prior shortcuts are shared, so interior= must not change them."""
    assert LogUniformRho(0.0).grid(5, interior=True).shape == (1, 0)
    assert float(LogUniformRho(1.0).grid(1, interior=True)) == 0.0


def test_discrete_support_deals_balanced_rows_on_the_eval_grid():
    """support>0: sample() must land exactly on the interior grid with balanced per-point counts,
    so every control point is a stratum for the per-point flux ratio and meters."""
    torch.manual_seed(0)
    prior = LogUniformRho(0.5, support=5)
    g = prior.grid(5, interior=True).reshape(-1)
    rho = prior.sample(23)
    assert rho.shape == (23, 1)
    vals, counts = torch.unique(rho, return_counts=True)
    assert torch.allclose(vals, g)
    assert counts.max() - counts.min() <= 1  # balanced deal, remainder spread by the shuffle
    # continuous prior and disabled prior are unchanged
    assert LogUniformRho(0.5).sample(7).shape == (7, 1)
    assert LogUniformRho(0.0, support=5).sample(7).shape == (7, 0)


def test_uniform_axis_maps_rho_onto_the_bounds():
    ax = UniformRho(2.01, 2.7)
    assert ax.num_rho == 1 and ax.enabled is True
    rho = ax.sample(10_000)
    assert rho.shape == (10_000, 1)
    assert float(rho.min()) >= -1.0 and float(rho.max()) <= 1.0
    v = ax.value(rho)
    assert float(v.min()) >= 2.01 and float(v.max()) <= 2.7
    assert abs(float(v.mean()) - 2.355) < 0.01
    g = ax.grid(3)  # endpoint grid: the anchors of a linear axis sit AT the bounds
    assert ax.value(g).tolist() == pytest.approx([2.01, 2.355, 2.7])
    with pytest.raises(AssertionError, match="hi > lo"):
        UniformRho(2.7, 2.7)


def test_uniform_axis_support_deals_onto_the_eval_grid():
    """support>0 makes the r draw land EXACTLY on its eval points, so rows coincide across both
    columns and the flux gets a product stratum instead of one row."""
    torch.manual_seed(0)
    ax = UniformRho(2.01, 2.7, support=3)
    rho = ax.sample(31)
    vals, counts = torch.unique(rho, return_counts=True)
    assert torch.allclose(vals, ax.grid(3).reshape(-1))
    assert counts.max() - counts.min() <= 1
    assert ax.value(rho).unique().tolist() == pytest.approx([2.01, 2.355, 2.7])
    assert torch.unique(UniformRho(2.01, 2.7).sample(64)).shape[0] == 64  # continuous unchanged


def test_product_prior_samples_each_axis_independently():
    """Axis 0 keeps its balanced discrete deal, axis 1 stays a continuous iid draw -- the flux
    strata come from column 0 while column 1 varies freely within each."""
    torch.manual_seed(0)
    prior = ProductRho([LogUniformRho(0.5, support=5), UniformRho(2.01, 2.7)])
    assert prior.num_rho == 2 and prior.enabled is True
    rho = prior.sample(1000)
    assert rho.shape == (1000, 2)
    vals, counts = torch.unique(rho[:, 0], return_counts=True)
    assert vals.shape[0] == 5 and counts.max() - counts.min() <= 1
    assert torch.unique(rho[:, 1]).shape[0] == 1000  # continuous: no repeats
    assert torch.equal(prior.scale(rho), LogUniformRho(0.5).scale(rho))  # axis 0 semantics


def test_product_value_reads_the_axis_own_column():
    """Every axis reads column 0 of what it is given, so the accessor must slice -- passing full
    rho to axes[1].value would silently return axis 0's coordinate (the em2d r-label bug)."""
    prior = ProductRho([LogUniformRho(0.5, support=3), UniformRho(2.01, 2.7)])
    rho = torch.tensor([[-1.0, 1.0], [0.5, -1.0]])
    assert prior.value(rho, 1).tolist() == pytest.approx([2.7, 2.01])
    assert not torch.allclose(
        prior.value(rho, 1), prior.axes[1].value(rho)
    )  # the trap, stays wrong


def test_product_grid_is_the_axis0_major_meshgrid():
    prior = ProductRho([LogUniformRho(0.5, support=3), UniformRho(2.0, 3.0)])
    g = prior.grid([3, 2], interior=[True, False])
    assert g.shape == (6, 2)
    m = LogUniformRho(0.5).grid(3, interior=True).reshape(-1)
    assert torch.equal(g[:, 0], m.repeat_interleave(2))  # axis 0 varies slowest
    assert torch.equal(g[:, 1], torch.tensor([-1.0, 1.0]).repeat(3))
    # a scalar count/flag broadcasts to every axis
    assert torch.equal(prior.grid(3, interior=True), prior.grid([3, 3], interior=[True, True]))


def test_rho_groups_recovers_the_strata_of_a_discrete_prior():
    """The grouping that replaced the global Legendre basis: rows sharing a control point EXACTLY on
    every column form one stratum, and the inverse indices address them."""
    torch.manual_seed(0)
    prior = LogUniformRho(0.5, support=4)
    rho = prior.sample(40)
    inv, n_groups = rho_groups(rho)
    assert n_groups == 4 and inv.shape == (40,)
    for k in range(n_groups):
        assert torch.unique(rho[inv == k], dim=0).shape[0] == 1  # one control point per stratum
    # a product prior strata on the FULL row, so a discrete x continuous product is NOT stratified
    prod = ProductRho([LogUniformRho(0.5, support=4), UniformRho(2.01, 2.7)])
    assert rho_groups(prod.sample(40)) is None
    assert prod.support == 0
    assert (
        ProductRho([LogUniformRho(0.5, support=4), UniformRho(2.01, 2.7, support=3)]).support == 12
    )


def test_rho_groups_declines_a_continuous_prior_and_an_empty_rho():
    """min_rows is what separates a stratification from a per-row split: a continuous draw gives one
    row per point, which is no grouping at all. min_rows=1 accepts it anyway (the flux does, and
    warns), and a rho-free march has nothing to group."""
    torch.manual_seed(0)
    rho = LogUniformRho(0.5).sample(64)
    assert rho_groups(rho) is None  # default min_rows=2: one row per point is not a stratum
    inv, n_groups = rho_groups(rho, min_rows=1)
    assert n_groups == 64 and inv.shape == (64,)
    assert rho_groups(torch.zeros(8, 0)) is None  # no rho channel
    assert rho_groups(LogUniformRho(0.5, support=1).sample(8)) is None  # a single point
    assert rho_groups(None) is None
