"""Telemetry: slot lifecycle, the npz layout, and the stepper recorder."""

import math
import types

import numpy as np
import pytest
import torch

from experiments.telemetry import StepRecorder, Telemetry, _ess
from tests.beans.ode.conftest import ConstBath, ConstParticle, make_stepper
from tests.experiments.conftest import RecordingTelemetry


def _one_slot(tel, clock, **step):
    tel.begin_step()
    for k, v in step.items():
        tel.rec(k, v)
    tel.end_step(clock)


def test_slot_alignment_backpad_and_rebegin():
    tel = Telemetry(n_species=2, batchsize=1000)
    _one_slot(tel, 0.0, fres=1.0)
    tel.begin_step()
    tel.rec("fres", 9.9)
    tel.begin_step()  # a rejected retry leaves no trace
    tel.rec("fres", 0.5)
    tel.rec("err", 0.3)
    tel.end_step(1.0)
    assert tel.step.get("fres", []) == [1.0, 0.5]
    assert tel.step.get("err", []) == [None, 0.3]
    assert tel.clock == [0.0, 1.0]


def test_npz_layout(tmp_path):
    """The contract the analysis scripts read with a plain np.load."""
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
    assert back["aux/pretrain_val_loss"].tolist() == [1e-2, 1e-4, 1e-6]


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


def test_recorded_step_meters_and_commit():
    """Recording must commit exactly what an unobserved step commits."""
    runs = [_recorded_step(record) for record in (False, True)]
    (bare, bare_toy, _), (res, toy, tel) = runs
    assert res["converged"]
    assert (bare["converged"], bare["iters"]) == (res["converged"], res["iters"])
    assert float(bare_toy.theta.detach()[0]) == float(toy.theta.detach()[0])
    sig = tel.species.get("sigma_rel")
    assert len(sig) == 1 and sig[0] == pytest.approx(0.5, rel=1e-9)
    assert tel.step.get("wall_coll") >= 0.0
    assert tel.step.get("wall_train") is None  # wall_train only under a madnis bath
    assert len(tel.picard["redchi2"]) == res["iters"]


def test_ess():
    t = torch.tensor
    assert _ess(t([1.0] * 100)) == pytest.approx(100.0)
    assert _ess(t([1e6] + [1.0] * 99)) == pytest.approx(1.0, abs=1e-3)
    assert _ess(t([2.0, -2.0, 0.0, 0.0])) == pytest.approx(2.0)  # signs and zeros don't count
    assert math.isnan(_ess(t([0.0, 0.0])))


def test_madnis_meters_fold_training_step_output():
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    bath = ConstBath(const=2.0, std=1.0)
    diag = {"a": {"gnorm": 2.0, "ess": 0.5, "masked": 0.25}, "b": None}  # b was skipped
    bath.madnis = types.SimpleNamespace(enabled=True, training_step=lambda: diag)
    tel = RecordingTelemetry()
    stepper = make_stepper(toy, bath, batchsize=8, observer=StepRecorder(tel, bath))
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    res = stepper.run_step(0.0, 0.1)
    assert tel.picard["madnis_gnorm"] == [2.0] * res["iters"]
    assert tel.picard["madnis_ess"] == [0.5] * res["iters"]
    assert tel.picard["madnis_masked"] == [0.25] * res["iters"]
    assert tel.step["wall_train"] >= 0.0
