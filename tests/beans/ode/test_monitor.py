"""ConservationMonitor: per-step telemetry accumulation and its summary_dict()/audit_line() accessors."""

import math

import pytest

from beans.ode.monitor import ConservationMonitor, _classify_severity, _lag1_autocorr, _Series


class _Logger:
    def __init__(self):
        self.warnings = []

    def info(self, *a, **k):
        pass

    def warning(self, msg, *a, **k):
        self.warnings.append(msg)


def _rec(
    telemetry=None, eta_diag=None, budget_n=None, budget_E=None, dn=None, dE=None, rolled_back=False
):
    return {
        "telemetry": telemetry,
        "eta_diag": eta_diag,
        "budget_n": budget_n,
        "budget_E": budget_E,
        "dn": dn,
        "dE": dE,
        "rolled_back": rolled_back,
    }


def test_summary_dict_empty_before_any_update():
    mon = ConservationMonitor(_Logger())
    d = mon.summary_dict()
    assert d["steps"] == 0
    assert d["flux_n"] == {
        "sum": 0.0,
        "total_z": 0.0,
        "cusum_sig": 0.0,
        "empirical_t": 0.0,
        "sign_frac": 0.0,
        "n": 0,
        "blown_up": False,
    }
    assert d["jack_n"] == {
        "sum": 0.0,
        "total_z": 0.0,
        "cusum_sig": 0.0,
        "empirical_t": 0.0,
        "sign_frac": 0.0,
        "n": 0,
        "blown_up": False,
    }


def test_summary_dict_matches_manual_accumulation():
    mon = ConservationMonitor(_Logger())
    telems = [
        {
            "flux_n": 0.01,
            "flux_n_se": 0.02,
            "flux_E": -0.03,
            "flux_E_se": 0.01,
            "jack_n": 0.001,
            "jack_n_se": 0.002,
        },
        {
            "flux_n": -0.02,
            "flux_n_se": 0.02,
            "flux_E": 0.01,
            "flux_E_se": 0.01,
            "jack_n": -0.002,
            "jack_n_se": 0.001,
        },
    ]
    for i, tel in enumerate(telems):
        mon.update(_rec(telemetry=tel), t=float(i))

    d = mon.summary_dict()
    assert d["steps"] == 2
    assert d["flux_n"]["n"] == 2
    assert d["flux_n"]["sum"] == pytest.approx(0.01 - 0.02)
    expected_total_z = (0.01 - 0.02) / math.sqrt(0.02**2 + 0.02**2)
    assert d["flux_n"]["total_z"] == pytest.approx(expected_total_z)
    assert d["jack_n"]["n"] == 2
    assert d["jack_n"]["sum"] == pytest.approx(0.001 - 0.002)


def test_history_only_includes_populated_channels():
    mon = ConservationMonitor(_Logger())
    assert mon.history() == {}
    mon.update(_rec(telemetry={"flux_n": 0.1, "flux_n_se": 0.2}), t=1.0)
    hist = mon.history()
    assert hist["flux_n"] == [(1.0, 0.1, 0.2)]
    assert "flux_E" not in hist  # never populated -- excluded, not present-as-empty
    assert "rich_n" not in hist  # not strided in this test


def test_summary_dict_skips_none_record():
    mon = ConservationMonitor(_Logger())
    mon.update(None, t=0.0)
    mon.update(_rec(telemetry={"flux_n": 0.5, "flux_n_se": 0.1}), t=1.0)
    d = mon.summary_dict()
    assert d["steps"] == 1
    assert d["flux_n"]["n"] == 1
    assert d["flux_E"]["n"] == 0


def test_series_accumulation_all_channels():
    mon = ConservationMonitor(_Logger())
    gn_ns = [0.01, 0.012, 0.008]  # one-signed but NOT constant -- empirical_t needs nonzero scatter
    for i in range(3):
        eta = {
            "gn_n": [gn_ns[i]],
            "gn_E": [0.02],
            "pin_n": [0.03],
            "pin_E": [0.04],
            "gn_n_joint": gn_ns[i],
            "gn_E_joint": 0.02,
            "pin_n_joint": 0.03,
            "pin_E_joint": 0.04,
        }
        mon.update(
            _rec(
                telemetry={"jack_E": 0.001 * (i + 1), "jack_E_se": 0.001},
                eta_diag=eta,
                budget_n=[0.001],
                budget_E=[0.002],
                dn=[0.01],
                dE=[0.02],
            ),
            t=float(i),
        )
    assert mon.step == 3
    assert mon.gn["n"].n == 3 and mon.gn["n"].sum == pytest.approx(sum(gn_ns))
    assert mon.pin["E"].n == 3 and mon.pin["E"].sum == pytest.approx(0.12)
    assert mon.joint_gn["n"].sum == pytest.approx(sum(gn_ns))
    assert mon.budget["n"].sum == pytest.approx(0.003)
    # gn/pin/budget carry no SE at all -> total_z/cusum_sig stay exactly 0 by construction
    assert mon.gn["n"].total_z == 0.0 and mon.gn["n"].cusum_sig == 0.0
    # a one-signed, scattered sequence still shows up in empirical_t
    assert mon.gn["n"].empirical_t != 0.0
    assert mon.jack["E"].n == 3
    assert mon.dn_hist == [0.01, 0.01, 0.01]
    # the committed channel accumulates the same exact-quadrature per-step drift (SE-free)
    assert mon.committed["n"].n == 3 and mon.committed["n"].sum == pytest.approx(0.03)
    assert mon.committed["E"].total_z == 0.0  # no SE -> empirical_t is the only significance stat


def test_audit_line_format():
    mon = ConservationMonitor(_Logger())
    mon.update(
        _rec(
            telemetry={
                "joint_flux_n": 0.5,
                "joint_flux_n_se": 0.625,
                "joint_flux_E": 1.2,
                "joint_flux_E_se": 1.0,
            }
        ),
        t=0.0,
    )
    line = mon.audit_line(
        t=1200.0,
        n_ratio=0.9992,
        e_ratio=1.00312,
        counters={"stall": 3, "resample": 1, "jump": 0, "cap": 0, "pin-skip": 0, "floor": 0},
    )
    assert line == (
        "[audit t=1.200e+03 step 1] n/n0=0.99920 e/e0=1.00312 | "
        "z: flux +0.8/+1.2 inj +0.0/+0.0 gn +0.0/+0.0 pin +0.0/+0.0 jack +0.0/+0.0 | "
        "3 stall 1 resample 0 jump 0 cap 0 pin-skip 0 floor"
    )
    # rich/shadow never fed (stride=0 equivalent) -> absent from the line
    assert "rich" not in line and "shadow" not in line


def test_committed_only_ingestion_skips_rolled_back():
    mon = ConservationMonitor(_Logger())
    tel = {"flux_n": 5.0, "flux_n_se": 0.1}
    mon.update(_rec(telemetry=tel, rolled_back=True), t=0.0)
    assert mon.step == 0
    assert mon.flux["n"].n == 0

    mon.update(_rec(telemetry=tel, rolled_back=False), t=1.0)
    assert mon.step == 1
    assert mon.flux["n"].n == 1


def test_se_zero_path_no_cusum_blowup():
    s = _Series()
    s.add(0.02, se=0.0, t=0.0)
    assert s.cusum_z == 0.0
    assert s.total_z == 0.0

    mon = ConservationMonitor(_Logger())
    mon.update(_rec(telemetry={"jack_n": 0.01}), t=0.0)  # jack_n_se missing entirely
    assert mon.jack["n"].cusum_z == 0.0
    assert mon.jack["n"].total_z == 0.0


def test_classify_severity_thresholds():
    assert _classify_severity(4.5, None) == "alarm"
    assert _classify_severity(2.9, None) == "ok"
    assert _classify_severity(3.2, None) == "watch"
    assert _classify_severity(3.2, 3.0) == "alarm"  # increasing on two consecutive >=3 looks
    assert _classify_severity(3.2, 3.5) == "watch"  # not increasing
    assert _classify_severity(3.9, 2.0) == "watch"  # previous look was below 3 -> no escalation


def test_live_blowup_event_logged_once():
    logger = _Logger()
    mon = ConservationMonitor(logger)
    mon.update(_rec(telemetry={"flux_n": 2e3, "flux_n_se": 1.0}), t=0.0)
    mon.update(_rec(telemetry={"flux_n": 2e3, "flux_n_se": 1.0}), t=1.0)
    blowup_warnings = [w for w in logger.warnings if "blowup channel=flux_n" in w]
    assert len(blowup_warnings) == 1


def test_summary_verdict_clean_vs_alarm():
    # _verdict() scans the JOINT channels (culprit-naming convention), so feed joint_inj_n/_se.
    clean = ConservationMonitor(_Logger())
    vals = [0.01, -0.01, 0.02, -0.02, 0.01, -0.01, 0.02, -0.02] * 3
    for i, v in enumerate(vals):
        clean.update(_rec(telemetry={"joint_inj_n": v, "joint_inj_n_se": 0.05}), t=float(i))
    assert "no significant one-signed drift" in clean._verdict()

    alarm = ConservationMonitor(_Logger())
    for i in range(20):
        v = 1.0 + (0.01 if i % 2 == 0 else -0.01)  # one-signed mean=1.0 with a little scatter
        alarm.update(_rec(telemetry={"joint_inj_n": v, "joint_inj_n_se": 0.01}), t=float(i))
    verdict = alarm._verdict()
    assert "alarm" in verdict and "inj_n" in verdict


def test_history_retention_and_lag1_autocorr():
    s = _Series()
    for i in range(5):
        s.add(float(i), se=0.1, t=float(i))
    assert s.history == [(float(i), float(i), 0.1) for i in range(5)]

    # linear ramp: lag-1 autocorr of a trend approaches +1 as n grows
    increasing = [float(i) for i in range(50)]
    assert _lag1_autocorr(increasing) > 0.8
    # alternating sequence: adjacent pairs always opposite sign -> strongly negative
    alternating = [1.0 if i % 2 == 0 else -1.0 for i in range(100)]
    assert _lag1_autocorr(alternating) < -0.9


def test_update_selection_winsorizes_blowup_and_survives_summary():
    """A diverged rejected attempt can feed an O(1e82) moment into sel; update_selection winsorizes
    the stored value (so summary()'s sd/z arithmetic can't overflow) while still tripping the blowup
    latch via the raw magnitude."""
    mon = ConservationMonitor(_Logger())
    for v in (0.01, -0.02, 0.015):
        mon.update_selection(v, 0.0, v, 0.0, t=1.0)
    mon.update_selection(9.22e82, 0.0, -9.22e82, 0.0, t=2.0)  # diverged Picard attempt
    d = mon.summary_dict()
    assert d["sel_n"]["blown_up"] is True  # latch preserved through the winsorization
    assert abs(d["sel_n"]["sum"]) <= 5e3  # stored value clamped at _SANITY_ABS, not ~1e82
    assert math.isfinite(d["sel_n"]["empirical_t"])  # overflow-safe sd
    mon.summary()  # must not raise on the winsorized values


def test_number_changing_exempts_number_flux_from_verdict():
    """A number-changing process (2->3) has nonzero true number flux, so a one-signed flux_n is
    physics, not bias -> exempt from the verdict alarm; flux_E stays checked. When number is
    conserved the same one-signed flux_n IS flagged."""

    def verdict(number_changing):
        mon = ConservationMonitor(_Logger(), number_changing=number_changing)
        for i in range(20):
            j = 0.1 + 0.01 * ((i % 3) - 1)  # one-signed positive with spread -> large empirical_t
            mon.update(
                _rec(
                    telemetry={
                        "joint_flux_n": j,
                        "joint_flux_n_se": 1e-4,
                        "joint_flux_E": 0.0,
                        "joint_flux_E_se": 1e-4,
                    }
                ),
                t=float(i),
            )
        return mon._verdict()

    assert "flux_n" not in verdict(True)  # exempted under number-changing
    assert "flux_n" in verdict(False)  # flagged when number is conserved


def test_committed_channel_flags_slow_drift_flux_probe_misses():
    """The committed channel catches a one-signed drift in the ACTUAL committed trajectory even
    when the collision-flux probe reads clean. committed_n stays exempt under a number-changing
    process."""

    def verdict(number_changing, drift_n):
        mon = ConservationMonitor(_Logger(), number_changing=number_changing)
        for i in range(30):
            d = -1e-3 * (1.0 + 0.1 * ((i % 3) - 1))  # one-signed with spread -> large empirical_t
            mon.update(
                _rec(
                    telemetry={
                        "joint_flux_n": 0.0,
                        "joint_flux_n_se": 1e-4,  # flux reads clean
                        "joint_flux_E": 0.0,
                        "joint_flux_E_se": 1e-4,
                    },
                    dn=[d if drift_n else 0.0],
                    dE=[d],
                ),
                t=float(i),
            )
        return mon._verdict()

    # number conserved, only energy walks: the flux probe is clean but committed_E IS flagged
    assert "committed_E" in verdict(False, drift_n=False)
    # number-changing: committed_n one-sidedness is physics (exempt); committed_E still catches the walk
    assert "committed_n" not in verdict(True, drift_n=True)
    assert "committed_E" in verdict(True, drift_n=True)
