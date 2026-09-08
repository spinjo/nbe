"""The Gauss-Newton fit weights and the per-species embedded-error and reduced-chi2 reductions."""

import math

import pytest
import torch

from .conftest import ConstBath, ConstParticle, iterate, make_stepper


def _residuals(g_targets, g_minuses, err_stds, weights, gs, errs=None):
    return iterate(
        g_targets=g_targets,
        g_minuses=g_minuses,
        errs=errs if errs is not None else [None] * len(gs),
        err_stds=err_stds,
        weights=weights,
        gs=gs,
    )


class _WeightP:  # minimal particle double exposing q = exp(log_prob) and g = fit_quantity
    g_measure, g_power = "eta", 0  # p=0: the outer surface IS get_log_prob (the only one here)

    def __init__(self, q, g):
        self._logq, self._g = q.log(), g

    def get_log_prob(self, y):
        return self._logq

    def outer_log_prob(self, y):
        return self.get_log_prob(y)

    def fit_quantity(self, condition, y):
        return self._g


def test_weights_are_pure_fisher():
    """GN weights are exactly 1/(q*g), eps-clamped only, so a dominating draw keeps its share."""
    stepper = make_stepper(ConstParticle(0.5), ConstBath(const=1.0))
    q = torch.ones(6)
    g = torch.tensor([0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    w = stepper._gn_inputs(_WeightP(q, g), None, None)[0]
    assert torch.allclose(w, 1.0 / (q * g))

    gh = torch.full((200,), 1.0)
    gh[0] = 1e-6
    wh = stepper._gn_inputs(_WeightP(torch.ones(200), gh), None, None)[0]
    assert float((wh / wh.sum()).max()) > 0.9  # no cap


def test_embedded_error_combines_species_by_max_not_pooled():
    """The local-error norm takes the max over species, so a small block is not diluted."""
    stepper = make_stepper([ConstParticle(0.5), ConstParticle(0.5)], ConstBath(const=[0.0, 0.0]))
    en = stepper.error_norm
    en.atol, en.rtol, en.c_mc = 0.0, 0.0, 1.0  # sc = std -> err = rms(e/std)
    N_big, N_small = 400, 1
    err_big = torch.ones(N_big)  # many samples at the noise scale -> WRMS = 1
    std_big = torch.ones(N_big)
    g_big = torch.ones(N_big)
    err_small = 10.0 * torch.ones(N_small)  # a single badly-resolved sample, e/std = 10
    std_small = torch.ones(N_small)
    g_small = torch.ones(N_small)
    gs = [g_big, g_small]  # residual 0: only the embedded-error term is under test
    _chi, _sval, _fres, norm = stepper._residual_metrics(
        _residuals(gs, gs, [std_big, std_small], gs, gs, errs=[err_big, err_small])
    )
    assert norm == pytest.approx(10.0, rel=1e-9)  # max(1.0, 10.0), the least-converged species
    pooled = math.sqrt((N_big * 1.0 + N_small * 100.0) / (N_big + N_small))
    assert pooled < 1.2 and norm > 8 * pooled  # the max exposes what the pooled norm hides


def test_reduced_chi2_worst_species_and_noisefree_residual():
    """The joint reduced chi2 is the max over species, a noise-free one read off its residual."""
    torch.manual_seed(0)
    a, b = ConstParticle(0.7), ConstParticle(0.7)
    stepper = make_stepper([a, b], ConstBath(const=[0.0, 0.0]))
    stepper.error_norm.atol = 1e-6
    Ns = 8
    condition_s = torch.zeros(Ns, 0)  # one row per outer sample: fit_quantity vmaps them together
    for p in (a, b):
        p.prepare(torch.zeros(1, 0).expand(Ns, -1))
    ys = [torch.zeros(Ns), torch.zeros(Ns)]

    g_minus = [0.7 * torch.ones(Ns), 0.7 * torch.ones(Ns)]
    w = [torch.ones(Ns), torch.ones(Ns)]
    p_hats = [p.fit_quantity(condition_s, ys[j]).reshape(-1) for j, p in enumerate((a, b))]

    # noise-free species whose fit already matches the target -> residual 0 -> does not block
    g_matched = [0.7 + 3.0 * torch.ones(Ns), 0.7 + torch.zeros(Ns)]
    stds = [torch.ones(Ns), torch.zeros(Ns)]
    chi, _sval, _fres, _err = stepper._residual_metrics(
        _residuals(g_matched, g_minus, stds, w, p_hats)
    )
    assert chi == pytest.approx(9.0 / stepper._CHI2_1_MEDIAN, rel=1e-9)  # the noisy species alone
    both_matched = [0.7 * torch.ones(Ns), 0.7 * torch.ones(Ns)]
    assert stepper._residual_metrics(_residuals(both_matched, g_minus, stds, w, p_hats))[0] == 0.0

    # an unsolved noise-free target reads against noisefree_atol + noisefree_rtol*|g|
    g_unsolved = [0.7 * torch.ones(Ns), (0.7 + 0.35) * torch.ones(Ns)]
    chi2, _sval2, fres2, _err2 = stepper._residual_metrics(
        _residuals(g_unsolved, g_minus, stds, w, p_hats)
    )
    sc = stepper.error_norm.noisefree_atol + stepper.error_norm.noisefree_rtol * (0.7 + 0.35)
    assert chi2 == pytest.approx((0.35 / sc) ** 2, rel=1e-9)
    assert chi2 > stepper.picard.chi2_acc

    # fres scores the same residual against the local-error band, which is decades looser
    sc_f = stepper.error_norm.atol + stepper.error_norm.rtol * 0.7  # std == 0 here
    assert fres2 == pytest.approx((0.35 / sc_f) ** 2, rel=1e-9)

    # the per-species vectors reach telemetry before the maxima collapse them
    tel = stepper.tel
    assert tel._open_species["res_redchi2"] == pytest.approx([0.0, (0.35 / sc) ** 2], rel=1e-9)
    assert tel._open_species["res_fres"][1] == pytest.approx((0.35 / sc_f) ** 2, rel=1e-9)
    assert tel._open_species["res_err"] is None  # no embedded estimate was supplied
    # sval is unnormalised and in each species' own units, so record whose it is
    assert tel._open_step["sval_owner"] == max(
        range(2), key=tel._open_species["res_sval"].__getitem__
    )
