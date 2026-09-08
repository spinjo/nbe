"""Telemetry: slot lifecycle, curve alignment, step_line, the npz layout and the _cumsum helper."""

import numpy as np

from beans.telemetry import Telemetry
from beans.telemetry_plots import _cumsum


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
