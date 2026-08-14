"""Telemetry collection-class unit tests: slot lifecycle, curve alignment, step_line, npz
round-trip, and the ess / pareto_k / max_share / _derived helpers."""

import math

import pytest
import torch

from beans.estimators import ess, max_share, pareto_k
from beans.telemetry import Telemetry
from beans.telemetry_plots import _cumsum, _derived


def _one_slot(tel, clock, **step):
    tel.begin_step()
    for k, v in step.items():
        tel.rec(k, v)
    tel.end_step(clock)


def test_slot_alignment_and_backpad():
    tel = Telemetry(n_species=2)
    _one_slot(tel, 0.0, fres=1.0)
    # a curve that first appears at slot 1 must be back-padded with None for slot 0
    tel.begin_step()
    tel.rec("fres", 0.5)
    tel.rec("err", 0.3)
    tel.end_step(1.0)
    assert tel.n_steps() == 2
    assert tel.get("fres") == [1.0, 0.5]
    assert tel.get("err") == [None, 0.3]
    assert tel.clock == [0.0, 1.0]


def test_rebegin_discards_scratch():
    tel = Telemetry(n_species=1)
    tel.begin_step()
    tel.rec("fres", 9.9)  # a rejected retry attempt
    tel.begin_step()  # re-begin drops it
    tel.rec("fres", 0.1)
    tel.end_step(0.0)
    assert tel.get("fres") == [0.1]


def test_species_and_picard():
    tel = Telemetry(n_species=3)
    tel.begin_step()
    tel.rec_species("ess", [1.0, 2.0, None])
    tel.rec_iter("step_scale", 1.0)
    tel.rec_iter("step_scale", 0.5)
    tel.end_step(0.0)
    assert tel.get_species("ess") == [[1.0, 2.0, None]]
    assert tel.get_species_line("ess", 1) == [2.0]
    assert tel.get_picard("step_scale") == [[1.0, 0.5]]


def test_step_line_omits_absent_fields():
    tel = Telemetry(n_species=2)
    tel.begin_step()
    tel.rec("dt", 0.05)
    tel.rec("iters", 7)
    tel.rec("flag", "healthy")
    tel.rec("reason", "mc-floor")
    tel.rec("n_over_n0", 0.99612)
    tel.rec("e_over_e0", 0.99488)
    tel.rec("fres", 0.31)
    tel.rec("err", 0.62)
    tel.rec_species("drift_n", [-1.2e-5, 0.0])
    tel.rec_species("ess", [3.0, 1000.0])
    line = tel.step_line("t=1.234e-03", extra="N_eff=3.04")
    assert "n/n0=0.99612" in line and "e/e0=0.99488" in line
    assert line.endswith("[healthy/mc-floor]")  # every line carries the exit reason, once
    assert "N_eff=3.04" in line
    assert "ess=3" in line  # min over species; raw count when no batchsize is known
    assert "dn=-1.2e-05" in line
    assert "fres=0.31" in line
    # a field that is absent OR recorded as None is omitted
    tel.begin_step()
    tel.rec("flag", "noop")
    tel.rec("n_over_n0", 1.0)
    tel.rec("e_over_e0", None)
    tel.rec("fres", None)
    line2 = tel.step_line("t=0")
    assert "err=" not in line2
    assert "fres=" not in line2
    assert "e/e0=nan" in line2  # the always-on fields fall back to nan instead of raising


def test_step_line_renders_ess_as_a_batch_percentage():
    """With a known batch the ess field renders as a percentage, so it is comparable across runs
    with different batch sizes."""
    tel = Telemetry(n_species=2, batchsize=2000)
    tel.begin_step()
    tel.rec("flag", "healthy")
    tel.rec("n_over_n0", 1.0)
    tel.rec("e_over_e0", 1.0)
    tel.rec_species("ess", [1960.0, 2000.0])
    assert "ess=98%" in tel.step_line("t=0")  # min over species, as a fraction of the batch


def test_npz_roundtrip(tmp_path):
    tel = Telemetry(n_species=2, clock_label="x", log_clock=True, batchsize=64)
    tel.begin_step()
    tel.rec("fres", 0.5)
    tel.rec("flag", "healthy")
    tel.rec("reason", "mc-floor")
    tel.rec("held", False)
    tel.rec_species("drift_n", [1e-3, -2e-3])
    tel.rec_iter("step_scale", 1.0)
    tel.rec_iter("step_scale", 0.5)
    tel.rec_iter("cond", 3.0)
    tel.end_step(0.1)
    tel.begin_step()
    tel.rec("fres", 0.2)  # no flag this slot -> string hole
    tel.rec("held", True)
    tel.rec_iter("step_scale", 1.0)  # `cond` absent this slot -> the picard column holds None
    tel.end_step(0.2)
    tel.set_aux("pretrain_val_loss", [1e-2, 1e-4, 1e-6])  # own axis, not clock-aligned

    path = tmp_path / "telemetry.npz"
    tel.save_npz(str(path))
    back = Telemetry.load_npz(str(path))

    assert back.n_species == 2
    assert back.clock_label == "x"
    assert back.log_clock is True
    assert back.batchsize == 64
    assert back.clock == [0.1, 0.2]
    assert back.get("fres") == [0.5, 0.2]
    assert back.get("flag") == ["healthy", None]  # string hole preserved
    assert back.get("held") == [0.0, 1.0]  # bools -> 0/1 float
    assert back.get_species("drift_n")[0] == [1e-3, -2e-3]
    assert back.get_picard("step_scale") == [[1.0, 0.5], [1.0]]
    assert back.get_picard("cond") == [[3.0], []]  # a None trajectory saves/loads as empty
    assert back.get_aux("pretrain_val_loss") == [1e-2, 1e-4, 1e-6]  # 3 entries vs 2 clock slots


def test_ess():
    assert ess([1.0] * 100) == pytest.approx(100.0)  # uniform -> every draw counts
    assert ess([1e6] + [1.0] * 99) == pytest.approx(1.0, abs=1e-3)  # one draw carries it all
    assert ess([2.0, 2.0, 0.0, 0.0]) == pytest.approx(2.0)  # zero weights don't count
    assert math.isnan(ess([]))
    assert math.isnan(ess([0.0, 0.0]))


def test_derived_propagates_holes():
    tel = Telemetry(n_species=1)
    _one_slot(tel, 0.0, a=4.0, b=2.0)
    _one_slot(tel, 1.0, a=9.0)  # b missing -> hole
    _one_slot(tel, 2.0, a=1.0, b=0.0)  # division by zero -> hole, not a crash
    assert _derived(tel, lambda x, y: x / y, "a", "b") == [2.0, None, None]
    assert _derived(tel, lambda x: x, "missing") == []  # a curve never recorded


def test_cumsum_skips_held_slots():
    clock = [0.0, 1.0, 2.0, 3.0]
    vals = [1.0, 10.0, None, 2.0]
    assert _cumsum(clock, vals) == ([0.0, 1.0, 3.0], [1.0, 11.0, 13.0])
    # a held slot was rolled back, so it contributes nothing to the running sum
    assert _cumsum(clock, vals, skip=[False, True, False, False]) == ([0.0, 3.0], [1.0, 3.0])
    assert _cumsum(clock, [], skip=[False] * 4) == ([], [])


def test_max_share():
    assert max_share([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.25)
    assert max_share([0.0, 0.0, 10.0]) == pytest.approx(1.0)
    assert math.isnan(max_share([]))


def test_pareto_k_heavy_vs_light():
    torch.manual_seed(0)
    light = torch.rand(2000) + 0.5  # bounded -> thin tail
    k_light = pareto_k(light)
    heavy = torch.rand(2000) ** (-1.0 / 0.9)  # Pareto-like, shape ~0.9 -> fat tail
    k_heavy = pareto_k(heavy)
    assert k_light < 0.7
    assert k_heavy > 0.7
    assert math.isnan(pareto_k(torch.ones(5)))  # too small to fit
