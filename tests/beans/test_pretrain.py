import pytest
import torch

from beans.conditioning import ConditionPrior
from beans.particle import LearnedParticle
from beans.pretrain import (
    Z_DECADES,
    equilibrium_pretrain_closure,
    fisher_rao_weights,
    pretrain_batch,
    validation_grid,
)


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def _particle(temperature=1.0, mass=0.0):
    return LearnedParticle(
        condition_dim=0,
        mass=mass,
        is_boson=True,
        temperature=temperature,
        dofs=1,
        generator_kwargs=dict(n_dist=8, conc_mean=2, conc_std=5, rate_mean=1, rate_std=1),
    )


def test_validation_grid_spans_the_fit_window():
    """validation_grid is the deterministic log-spaced z=y/T grid over Z_DECADES."""
    g = validation_grid(257)
    lo, hi = Z_DECADES
    assert g.shape == (257,)
    torch.testing.assert_close(g[0], torch.tensor(10.0**lo))
    torch.testing.assert_close(g[-1], torch.tensor(10.0**hi))
    dlog = g.log10().diff()
    torch.testing.assert_close(dlog, dlog[0].expand_as(dlog))


def test_pretrain_batch_draws_from_the_particles_own_law():
    """The draw is the particle's own outer law, weighted by the LOG density it was drawn from --
    never exponentiated, so a tail sample with q below the dtype's tiny stays exact."""
    torch.manual_seed(0)
    p = _particle()
    condition0 = torch.zeros(1, p.condition_dim)
    _, y, target, w = pretrain_batch(p, condition0, 2000, p.equilibrium_g, ConditionPrior())
    assert y.shape == (2000,) and w.shape == (2000,)
    torch.testing.assert_close(w, fisher_rao_weights(p.outer_log_prob(y), target))


def test_pretrain_support_follows_the_model():
    """The support is DYNAMICAL: it tracks wherever training puts the model's mass, so no region of
    the line is left unsampled by construction (a fixed window leaves everything outside it free)."""
    p = _particle(temperature=2.5)
    condition0 = torch.zeros(1, p.condition_dim)

    torch.manual_seed(0)
    y_before = pretrain_batch(p, condition0, 4000, p.equilibrium_g, ConditionPrior())[1]
    with torch.no_grad():  # a large move of the fitted parameters
        p.net.generator_params.add_(torch.randn_like(p.net.generator_params))
    torch.manual_seed(0)
    y_after = pretrain_batch(p, condition0, 4000, p.equilibrium_g, ConditionPrior())[1]
    assert abs(float(y_after.median() / y_before.median()) - 1.0) > 0.05


def test_fisher_rao_weights_cancel_the_draw_density():
    """w = 1/(q*t) exactly, up to the mean-1 normalization: the q-sampled sum sum_i w_i r_i^2 is then
    an estimate of the fixed functional int r^2/t dy, whatever proposal q the draw came from."""
    torch.manual_seed(0)
    q = torch.rand(500) + 0.5
    t = torch.rand(500) + 0.5
    w = fisher_rao_weights(q.log(), t)
    torch.testing.assert_close(w.mean(), torch.tensor(1.0))
    wqt = w * q * t
    torch.testing.assert_close(wqt, wqt[0].expand_as(wqt))


def test_fisher_rao_weight_floor_bounds_the_relative_error_regime():
    """Flooring t at rel_floor*max(t) keeps 1/t relative-error weighting where the target is
    resolvable and turns into plain L2 below it, so the objective stays finite in the far tail."""
    log_q = torch.zeros(4)
    t = torch.tensor([1.0, 1e-4, 1e-8, 1e-12])
    w = fisher_rao_weights(log_q, t, rel_floor=1e-8)
    torch.testing.assert_close(w[3], w[2])  # both at the floor -> the same weight
    torch.testing.assert_close(w[1] / w[0], torch.tensor(1e4))  # above the floor -> still 1/t
    unfloored = fisher_rao_weights(log_q, t, rel_floor=0.0)
    torch.testing.assert_close(w[3] / w[0], torch.tensor(1e8))
    torch.testing.assert_close(unfloored[3] / unfloored[0], torch.tensor(1e12))


def test_fisher_rao_weights_survive_an_underflowing_product():
    """q and t both decay exponentially, so q*t underflows in the tail; the log-space build keeps the
    ratios exact where a direct 1/(q*t) would divide by zero."""
    log_q = torch.tensor([1e-30, 1e-200, 1e-300]).log()
    t = torch.tensor([1e-30, 1e-200, 1e-300])
    w = fisher_rao_weights(
        log_q, t, rel_floor=0.0
    )  # q*t spans 1e-60..1e-600, past fp64's min normal
    assert torch.isfinite(w).all() and (w[1:] > 0).all()
    torch.testing.assert_close(w[2] / w[1], torch.tensor(1e200))


def test_fisher_rao_weights_keep_a_tail_sample_whose_density_is_subnormal():
    """The draw density is consumed as a log, never as q: a tail sample with q below finfo.tiny keeps
    its true 1/q weight instead of being clamped up towards the whole batch's weight."""
    log_q = torch.tensor([-700.0, -720.0])  # q = 9.9e-305 and 2.0e-313 (subnormal)
    assert float(log_q[1].exp()) < torch.finfo(torch.float64).tiny
    w = fisher_rao_weights(log_q, torch.ones(2), rel_floor=0.0)
    torch.testing.assert_close(w[1] / w[0], torch.tensor(20.0).exp())


def test_equilibrium_closure_targets_equilibrium_g_on_its_own_support():
    """The closure emits (condition, y, equilibrium_g(y), w) per particle, condition broadcast to the batch."""
    torch.manual_seed(0)
    particles = [_particle(), _particle(mass=1.0)]
    condition0 = torch.zeros(1, particles[0].condition_dim)
    batch = equilibrium_pretrain_closure(particles, condition0, 64, ConditionPrior())()

    assert len(batch) == 2
    for p, (condition, y, target, weights) in zip(particles, batch, strict=True):
        assert y.shape == (64,) and condition.shape == (64, p.condition_dim)
        assert weights.shape == (64,) and torch.isfinite(weights).all()
        p.prepare(condition0)
        torch.testing.assert_close(target, p.equilibrium_g(y))
        torch.testing.assert_close(weights, fisher_rao_weights(p.outer_log_prob(y), target))
