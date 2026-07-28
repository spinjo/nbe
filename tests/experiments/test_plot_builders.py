"""Smoke tests for the shared plotting builders (xdependence / three-panel / stepping fres page):
synthetic plot data in, a well-formed PDF with the expected page count out. PdfPages.get_pagecount()
is read before close (no PDF parser dependency)."""

import matplotlib

matplotlib.use("Agg")

from matplotlib.backends.backend_pdf import PdfPages

from beans.telemetry import Telemetry
from experiments.distribution_plots import plot_three_panel
from experiments.xdependence_plots import plot_xdependence


def _feat(vals, std=None):
    f = {"mean": list(vals)}
    if std is not None:
        f["std"] = list(std)
    return f


def test_xdependence_pages_order_and_per_process(tmp_path):
    """One page per feature; per-process bracket features follow their base; overlays and a linear
    clock render; unknown features fall through to the end instead of being dropped."""
    x = [1.0, 2.0, 4.0]
    feats = {
        "n_over_n_eq": _feat([1.0, 1.5, 3.0]),
        "coll_over_h": _feat([1e-1, 1e-2, 1e-3], std=[1e-2, 1e-3, 1e-4]),
        "coll_over_h[a<->b]": _feat([5e-2, 5e-3, 5e-4], std=[1e-2, 1e-3, 1e-4]),
        "custom_feature": _feat([0.1, 0.2, 0.3]),
    }
    overlays = {"n_over_n_eq": [([1.0, 1.4, 2.9], dict(color="k", ls="--", lw=1), "reference")]}
    out = tmp_path / "xdep.pdf"
    with PdfPages(out) as file:
        plot_xdependence(file, x, [feats], clock_label="t", log_clock=False, overlays=overlays)
        assert file.get_pagecount() == 4
    assert out.stat().st_size > 0


def test_xdependence_multi_species(tmp_path):
    """Species with disjoint feature sets each contribute their pages; empty input is a no-op."""
    x = [1.0, 10.0]
    s0 = {"n": _feat([1.0, 0.5])}
    s1 = {"n": _feat([2.0, 1.0]), "n_eq": _feat([2.0, 0.9])}
    out = tmp_path / "xdep_multi.pdf"
    with PdfPages(out) as file:
        plot_xdependence(file, x, [s0, s1], clock_label="x", log_clock=True)
        assert file.get_pagecount() == 2  # n (both species), n_eq (species 1)
        plot_xdependence(file, [], [{}], clock_label="x")  # no data -> no pages
        assert file.get_pagecount() == 2


def test_three_panel_single_and_multi(tmp_path):
    """One page per setpoint (single) resp. per (setpoint, species) pair (multi)."""
    vals = {
        "z": [0.1, 1.0, 10.0],
        "learned": [1.0, 0.5, 0.01],
        "true": [1.1, 0.5, 0.011],
    }
    single = {1.0: vals, 2.0: vals}
    out = tmp_path / "three.pdf"
    with PdfPages(out) as file:
        plot_three_panel(
            file,
            single,
            learned_key="learned",
            true_key="true",
            labels=("f", "|d|", "|r|"),
            true_label="BE endpoint",
        )
        assert file.get_pagecount() == 2

    multi = {1.0: {0: vals, 1: vals}}
    out2 = tmp_path / "three_multi.pdf"
    with PdfPages(out2) as file:
        plot_three_panel(
            file,
            multi,
            learned_key="learned",
            true_key="true",
            labels=("f", "|d|", "|r|"),
            multi=True,
            fix_ylim=True,
            log_x=False,
        )
        assert file.get_pagecount() == 2


def _make_telemetry(n_slots=4):
    tel = Telemetry(1, clock_label="t", log_clock=False, batchsize=100)
    for i in range(n_slots):
        tel.begin_step()
        tel.rec("n_over_n0", 1.0 - 1e-3 * i)
        tel.rec("e_over_e0", 1.0 - 2e-3 * i)
        tel.rec("dt", 1.0)
        tel.rec("fres", 2.0 if i != 1 else 5.0)
        tel.rec("err", 0.5)
        tel.rec("iters", 3)
        tel.rec("cfl", 1e-2)
        tel.rec("wall_dt", 0.1)
        tel.rec("flag", "healthy")
        tel.rec("reason", "mc-floor")
        tel.rec("converged", i != 1)  # slot 1 not converged -> red-cross overlay
        tel.rec("rate_n", 1e-4)
        tel.rec("rate_n_se", 2e-6)
        tel.rec("shadow_n", 1.1e-4)
        tel.rec("shadow_n_se", 3e-6)  # with rate_n_se: feeds the derived gap-z / rel-se pages
        tel.rec("jack_n", 1e-9)
        tel.rec("rate_E", 2e-4)  # both channels, so the E-side pages are covered too
        tel.rec("rate_E_se", 4e-6)
        tel.rec("shadow_E", 2.1e-4)
        tel.rec("shadow_E_se", 5e-6)
        tel.rec("jack_E", 2e-9)
        tel.rec("mom_len", 1e-3)
        tel.rec("n_over_neq", 1.02)
        tel.rec("select_bias_n", 0.0)
        tel.rec("select_bias_E", 0.0)
        tel.rec("pin_load_n", 0.1)
        tel.rec("pin_load_E", 0.2)
        tel.rec("n_retry_shrink", 0)
        tel.rec("n_retry_resample", 0)
        tel.rec("held", False)
        tel.rec_species("ess", [96.0])
        tel.rec_species("fit_ess", [3.0])
        tel.rec_species("tail_k", [0.3])
        tel.rec_species("snr", [2.0])
        tel.rec_species("max_share", [0.2])
        tel.rec_species("drift_n", [-1e-3])
        tel.rec_species("drift_E", [-2e-3])
        tel.rec_species("solve_mot_n", [1e-3])
        tel.rec_species("pin_n", [1e-4])
        tel.rec_species("solve_mot_E", [2e-3])
        tel.rec_species("pin_E", [2e-4])
        tel.rec_species("hkappa", [50.0])
        for k in range(3):
            tel.rec_iter("fres", 1.0 / (k + 1))
            tel.rec_iter("cond", 10.0 * (k + 1))
            tel.rec_iter("step_scale", 1.0)
            tel.rec_iter("madnis_gnorm", 1e-2)  # flow-trainer page (absent on non-madnis runs)
        tel.end_step(float(i + 1))
    return tel


def test_stepping_pages_render_with_not_converged_crosses(tmp_path):
    """Telemetry.plot renders a march with a converged=False step (the red-cross overlay) without
    error, producing the one-quantity-per-page list of plots."""
    tel = _make_telemetry()
    out = tmp_path / "stepping.pdf"
    with PdfPages(out) as file:
        tel.plot(file, refs={"pi_tol": 1.0})  # batchsize guides come from the Telemetry itself
        # one standalone plot per quantity across all classes -> many pages
        assert file.get_pagecount() >= 7
    assert out.stat().st_size > 0


def test_telemetry_npz_written_and_reloadable(tmp_path):
    tel = _make_telemetry()
    path = tmp_path / "telemetry.npz"
    tel.save_npz(str(path))
    back = Telemetry.load_npz(str(path))
    assert back.n_steps() == tel.n_steps()
    assert back.get("fres") == tel.get("fres")
