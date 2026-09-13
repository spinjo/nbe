"""Telemetry: slot lifecycle, curve alignment, step_line, the npz layout, the _cumsum helper, and
the stepper recorder."""

import math
import types

import numpy as np
import pytest
import torch

from experiments.telemetry import StepRecorder, Telemetry, _ess
from experiments.telemetry_plots import _cumsum
from tests.beans.ode.conftest import ConstBath, ConstParticle, make_stepper
from tests.experiments.conftest import RecordingTelemetry


def _one_slot(tel, clock, **step):
    tel.begin_step()
    for k, v in step.items():
        tel.rec(k, v)
    tel.end_step(clock)


def test_slot_alignment_and_backpad():
    """A curve first recorded at a later slot is back-padded with None, keeping curves aligned."""
    tel = Telemetry(n_species=2, batchsize=1000)
    _one_slot(tel, 0.0, fres=1.0)
    # a curve that first appears at slot 1 must be back-padded with None for slot 0
    tel.begin_step()
    tel.rec("fres", 0.5)
    tel.rec("err", 0.3)
    tel.end_step(1.0)
    assert tel.step.get("fres", []) == [1.0, 0.5]
    assert tel.step.get("err", []) == [None, 0.3]
    assert tel.clock == [0.0, 1.0]


def test_rebegin_discards_scratch():
    """A second begin_step drops the unfinished slot, so a rejected retry leaves no trace."""
    tel = Telemetry(n_species=1, batchsize=1000)
    tel.begin_step()
    tel.rec("fres", 9.9)  # a rejected retry attempt
    tel.begin_step()  # re-begin drops it
    tel.rec("fres", 0.1)
    tel.end_step(0.0)
    assert tel.step.get("fres", []) == [0.1]


def test_species_and_picard():
    """Per-species curves are read back by index and Picard iterates are grouped per step."""
    tel = Telemetry(n_species=3, batchsize=1000)
    tel.begin_step()
    tel.rec_species("ess", [1.0, 2.0, None])
    tel.rec_iter("step_scale", 1.0)
    tel.rec_iter("step_scale", 0.5)
    tel.end_step(0.0)
    assert tel.species_line("ess", 1) == [2.0]
    assert tel.species_line("ess", 2) == [None]
    assert tel.picard.get("step_scale", []) == [[1.0, 0.5]]


def test_step_line_omits_absent_fields():
    """The log line renders the fields present in the slot; absent or None ones are left out."""
    tel = Telemetry(n_species=2, batchsize=1000)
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
    assert "n/n0=1.00000" in line2
    assert "e/e0" not in line2  # a species-less march (neff's EM-only run) records neither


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


def test_npz_layout(tmp_path):
    """The saved layout is the contract the analysis scripts read with a plain np.load."""
    tel = Telemetry(n_species=2, batchsize=1000)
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
    back = np.load(str(path), allow_pickle=True)

    assert back["clock"].tolist() == [0.1, 0.2]
    assert back["step/fres"].tolist() == [0.5, 0.2]
    assert back["legend/flag"].tolist() == ["healthy"]
    assert back["step/flag"].tolist() == [0, -1]  # string hole -> code -1
    assert back["step/held"].tolist() == [0.0, 1.0]  # bools -> 0/1 float
    assert back["spec/drift_n"][0].tolist() == [1e-3, -2e-3]
    assert back["picard/step_scale_lens"].tolist() == [2, 1]
    assert back["picard/step_scale_vals"].tolist() == [1.0, 0.5, 1.0]
    assert back["picard/cond_lens"].tolist() == [1, 0]  # a None trajectory saves as length 0
    assert back["aux/pretrain_val_loss"].tolist() == [1e-2, 1e-4, 1e-6]  # 3 entries, 2 clock slots


def test_cumsum_skips_held_slots():
    """_cumsum accumulates over the recorded slots and drops the ones marked as held."""
    clock = [0.0, 1.0, 2.0, 3.0]
    vals = [1.0, 10.0, None, 2.0]
    assert _cumsum(clock, vals) == ([0.0, 1.0, 3.0], [1.0, 11.0, 13.0])
    # a held slot was rolled back, so it contributes nothing to the running sum
    assert _cumsum(clock, vals, skip=[False, True, False, False]) == ([0.0, 3.0], [1.0, 3.0])
    assert _cumsum(clock, [], skip=[False] * 4) == ([], [])


def _recorded_step(record):
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    bath = ConstBath(const=2.0, std=1.0)
    tel = RecordingTelemetry()
    observer = StepRecorder(tel, bath) if record else None
    stepper = make_stepper(toy, bath, batchsize=8, observer=observer)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    return stepper.run_step(0.0, 0.1), toy, tel


def test_sigma_rel_and_wall_meters_recorded():
    """Per-species sigma_rel and the wall split land in the open telemetry slot."""
    res, _, tel = _recorded_step(record=True)
    assert res["converged"]
    sig = tel.species.get("sigma_rel")
    assert len(sig) == 1 and sig[0] == pytest.approx(0.5, rel=1e-9)
    assert tel.step.get("wall_coll") >= 0.0
    assert tel.step.get("wall_train") is None  # wall_train only under a madnis bath
    assert len(tel.picard["redchi2"]) == res["iters"]


def test_a_recorded_step_commits_exactly_as_an_unobserved_one():
    """The recorder only reads: a step commits bit for bit as it does without an observer."""
    results = []
    for record in (False, True):
        res, toy, _ = _recorded_step(record)
        results.append((res["converged"], res["iters"], float(toy.theta.detach()[0])))
    assert results[0] == results[1] and results[0][0]


def test_ess():
    """Effective sample size at the uniform, single-dominant and zero-weight limits."""
    t = torch.tensor
    assert _ess(t([1.0] * 100)) == pytest.approx(100.0)  # uniform -> every draw counts
    assert _ess(t([1e6] + [1.0] * 99)) == pytest.approx(1.0, abs=1e-3)  # one draw carries it all
    assert _ess(t([2.0, -2.0, 0.0, 0.0])) == pytest.approx(2.0)  # signs and zeros don't count
    assert math.isnan(_ess(t([0.0, 0.0])))


def test_madnis_meters_fold_what_the_wrapped_training_step_returned():
    """With a flow on, every iterate's madnis_* meters come from that iterate's training_step."""
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    bath = ConstBath(const=2.0, std=1.0)
    diag = {"a": {"gnorm": 2.0, "ess": 0.5}, "b": None}  # a skipped process reports None
    bath.madnis = types.SimpleNamespace(enabled=True, training_step=lambda: diag)
    tel = RecordingTelemetry()
    stepper = make_stepper(toy, bath, batchsize=8, observer=StepRecorder(tel, bath))
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    res = stepper.run_step(0.0, 0.1)
    assert tel.picard["madnis_gnorm"] == [2.0] * res["iters"]
    assert tel.picard["madnis_ess"] == [0.5] * res["iters"]
    assert tel.step["wall_train"] >= 0.0
