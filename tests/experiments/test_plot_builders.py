"""Smoke tests for the shared plotting builders (xdependence / three-panel / stepping fres page):
synthetic plot data in, a well-formed PDF with the expected page count out. PdfPages.get_pagecount()
is read before close (no PDF parser dependency)."""

import matplotlib

matplotlib.use("Agg")

from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import OmegaConf

from experiments.distribution_plots import plot_three_panel
from experiments.stepping_plots import plot_stepping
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


def _step(t, fres, converged, **kw):
    return {
        "t": t,
        "dt": 1.0,
        "fres": fres,
        "converged": converged,
        "iters": 3,
        "retries_shrink": 0,
        "retries_resample": 0,
        "flag": "healthy",
        "reason": None,
        "n_over_n0": 1.0,
        "e_over_e0": 1.0,
        **kw,
    }


def test_stepping_fres_page_with_not_converged_crosses(tmp_path):
    """plot_stepping renders a march with a converged=False step (the red-cross overlay) without
    error; the fres page exists among the produced pages."""
    cfg = OmegaConf.create(
        {"evolution": {"cfl_guard": None, "step_control": "fixed"}, "picard": {"snr_min": 1.0}}
    )
    steps = [_step(1.0, 2.0, True), _step(2.0, 5.0, False), _step(3.0, 1.0, True)]
    out = tmp_path / "stepping.pdf"
    with PdfPages(out) as file:
        plot_stepping(
            file,
            [steps],
            clock_label="t",
            log_clock=False,
            cfg=cfg,
            n_conserved=False,  # exercises the number-changing label branches too
            e_conserved=True,
        )
        # conservation n/n0 + e/e0, dt, iters, retries, flag timeline, fres = 7 pages minimum
        assert file.get_pagecount() >= 7
    assert out.stat().st_size > 0
