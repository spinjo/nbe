import pytest
import torch

from beans.conditioning import LogUniformRho, ProductRho, UniformRho, legendre_features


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


def test_legendre_order_one_is_exactly_ones():
    """phi_0 == 1, so moment rows at order 1 are the unweighted single-point rows bit-for-bit."""
    rho = 2 * torch.rand(128, 1) - 1
    assert torch.equal(legendre_features(rho, 1), torch.ones(128, 1))
    assert legendre_features(torch.zeros(5, 0), 1).shape == (5, 1)  # usable without a rho channel


def test_legendre_matches_the_closed_form():
    x = torch.linspace(-1.0, 1.0, 17)
    phi = legendre_features(x.unsqueeze(-1), 4)
    expect = torch.stack(
        [
            torch.ones_like(x),
            3**0.5 * x,
            5**0.5 * (3 * x**2 - 1) / 2,
            7**0.5 * (5 * x**3 - 3 * x) / 2,
        ],
        dim=1,
    )
    assert torch.allclose(phi, expect, atol=1e-12)


def test_legendre_is_orthonormal_under_the_prior():
    """Orthonormal under rho ~ U(-1, 1) -- that is what keeps the k x k moment Gram conditioned."""
    torch.manual_seed(0)
    rho = 2 * torch.rand(400_000, 1) - 1
    phi = legendre_features(rho, 5)
    gram = phi.T @ phi / phi.shape[0]
    assert torch.allclose(gram, torch.eye(5), atol=1e-2)


def test_legendre_needs_a_rho_channel_above_order_one():
    with pytest.raises(AssertionError):
        legendre_features(torch.zeros(4, 0), 3)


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


def test_legendre_tensor_product_is_the_outer_product_of_the_axes():
    torch.manual_seed(0)
    rho = 2 * torch.rand(64, 2) - 1
    phi = legendre_features(rho, [3, 2])
    assert phi.shape == (64, 6)
    f0 = legendre_features(rho[:, :1], 3)
    f1 = legendre_features(rho[:, 1:], 2)
    torch.testing.assert_close(phi, (f0.unsqueeze(-1) * f1.unsqueeze(1)).reshape(64, 6))
    assert torch.equal(phi[:, 0], torch.ones(64))  # column 0 stays the plain row
    # orthonormal under the product measure, same property as the 1-D basis
    big = 2 * torch.rand(400_000, 2) - 1
    p = legendre_features(big, [3, 2])
    assert torch.allclose(p.T @ p / p.shape[0], torch.eye(6), atol=1e-2)


def test_legendre_int_order_refuses_a_second_rho_channel():
    """Silently projecting column 0 of a wider rho was a measured bias trap: an int order must only
    ever see one channel."""
    with pytest.raises(AssertionError, match="rho channel"):
        legendre_features(torch.zeros(4, 2), 3)
    with pytest.raises(AssertionError, match="rho channel"):
        legendre_features(torch.zeros(4, 1), [3, 2])
