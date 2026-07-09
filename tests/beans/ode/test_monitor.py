"""ConservationMonitor: per-step telemetry accumulation and its summary_dict() accessor."""

import math

import pytest

from beans.ode.monitor import ConservationMonitor


class _Logger:
    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass


def test_summary_dict_empty_before_any_update():
    mon = ConservationMonitor(_Logger())
    d = mon.summary_dict()
    assert d["steps"] == 0
    assert d["flux_n"] == {"sum": 0.0, "total_z": 0.0, "cusum_sig": 0.0, "n": 0, "blown_up": False}
    assert d["jack"] == {"sum": 0.0, "cusum_sig": 0.0, "n": 0}


def test_summary_dict_matches_manual_accumulation():
    mon = ConservationMonitor(_Logger())
    recs = [
        {"Fn": 0.01, "Fn_se": 0.02, "FE": -0.03, "FE_se": 0.01, "jack_a": 0.001, "jack_a_se": 0.002},
        {"Fn": -0.02, "Fn_se": 0.02, "FE": 0.01, "FE_se": 0.01, "jack_a": -0.002, "jack_a_se": 0.001},
    ]
    for r in recs:
        mon.update(r)

    d = mon.summary_dict()
    assert d["steps"] == 2
    assert d["flux_n"]["n"] == 2
    assert d["flux_n"]["sum"] == pytest.approx(0.01 - 0.02)
    expected_total_z = (0.01 - 0.02) / math.sqrt(0.02**2 + 0.02**2)
    assert d["flux_n"]["total_z"] == pytest.approx(expected_total_z)
    assert d["jack"]["n"] == 2
    assert d["jack"]["sum"] == pytest.approx(0.001 - 0.002)


def test_summary_dict_skips_none_record():
    mon = ConservationMonitor(_Logger())
    mon.update(None)
    mon.update({"Fn": 0.5, "Fn_se": 0.1})
    d = mon.summary_dict()
    assert d["steps"] == 1
    assert d["flux_n"]["n"] == 1
    assert d["flux_E"]["n"] == 0
