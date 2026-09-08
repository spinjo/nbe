"""Equilibrium pretraining figure: NBE fit vs BE/FD and Adam convergence over seeds.
Reads equilibrium/, writes equilibrium.pdf."""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.ticker import LogLocator, MaxNLocator  # noqa: E402
from style import save, use_house_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = (
    ("boson_m0", r"boson, $m/T = 0$", "#6BAFD6"),
    ("boson_m1", r"boson, $m/T = 1$", "#0B4F8A"),
    ("fermion_m0", r"fermion, $m/T = 0$", "#E8820C"),
    ("fermion_m1", r"fermion, $m/T = 1$", "#7F2704"),
)
SEED = 0  # page 1's fit is seed-dependent; this is the seed shown
SEEDS_DIR = "seeds"
LONG_SEEDS_DIR = "seeds_long"
GRID_RTOL = 1e-12  # the four runs share one validation_grid; a mismatch means mismatched configs
XLIM = (0.0, 12.0)
TOP_YLIM = (0.0, 0.7)
DEV_YLIM = (1e-9, 1e-3)
DEV_YREF = (1e-4, 1e-6, 1e-8)
MAE_YLIM = (1e-8, 1e1)
ITER_REF = 100
ITER_LONG = 10000
ADAM_STYLE = dict(ls="--")
LOSS_CASES = ("boson_m0", "fermion_m0")
BAND_ALPHA = 0.18
FAIL_GAIN = 2.0  # below this multiple of the untrained network's MAE, a seed counts as failed
XLABEL = r"$y$"
YLABEL_X = -0.18
YLABEL_Y = 0.56
YLABEL_Y_DEV = 0.42
LEGEND_PAD = 0.6
LW = 1.9
TARGET_STYLE = dict(color="k", lw=0.9, ls="--", zorder=4)

# needs a LaTeX install (mathdesign/Charter); no silent font-fallback wanted
FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.215, right=0.965, top=0.919, bottom=0.194)
use_house_style(FONTSIZE)


def _history(tel):
    """One run's validation MAE per iteration, with the cumulative training seconds it cost."""
    step = tel["aux/pretrain_val_step"].astype(int)
    t = np.concatenate([[0.0], tel["aux/pretrain_train_time"]])[step]
    return dict(step=step, mae=tel["aux/pretrain_val_mae"], time=t)


def load_case(npz_dir, name, label, color):
    """One case's converged fit: the boundary distribution and its mixture split (page 1)."""
    mix = np.load(os.path.join(npz_dir, f"{name}.mixture.npz"))
    return dict(
        name=name,
        label=label,
        color=color,
        meta=json.loads(str(mix["meta"])),
        y=mix["y"],
        g=mix["g_learned"],
        g_target=mix["g_true"],  # the npz key is export_mixture's; the figure calls it the target
        components=mix["g_components"],
        weights=mix["weights"],
    )


def load_all(npz_dir):
    return [load_case(npz_dir, name, label, color) for name, label, color in CASES]


def _load_runs(npz_dir, subdir, pattern, what):
    """Every seed npz matching one pattern, as histories tagged with the seed in the filename."""
    paths = sorted(glob.glob(os.path.join(npz_dir, subdir, pattern)))
    if not paths:
        raise SystemExit(f"{what}: no seed npz under {subdir}/ -- run equilibrium_runs.sh")
    runs = []
    for path in paths:
        h = _history(np.load(path))
        h["seed"] = int(os.path.basename(path).split(".")[1][1:])
        runs.append(h)
    return runs


def load_seeds(npz_dir, name):
    """Every seed's natgrad/adam histories for one LOSS_CASE, keyed by optimizer."""
    return {
        key: _load_runs(npz_dir, SEEDS_DIR, f"{name}.s*.{suffix}.npz", f"{name}/{key}")
        for key, suffix in (("natgrad", "telemetry"), ("adam", "adam_telemetry"))
    }


def load_long_seeds(npz_dir, name):
    """Every seed's Adam history over the page-3 window."""
    return _load_runs(npz_dir, LONG_SEEDS_DIR, f"{name}.s*.adam_telemetry.npz", f"{name}/adam long")


def _failed(history, s_max=ITER_REF):
    """A run that went non-finite or never got off the untrained network's error."""
    mae = history["mae"][history["step"] <= s_max]
    return not np.all(np.isfinite(mae)) or mae.min() * FAIL_GAIN > mae[0]


def keep_drop(runs, s_max=ITER_REF):
    """One optimizer's runs, split into the ones the band uses and the ones it drops."""
    return [r for r in runs if not _failed(r, s_max)], [r for r in runs if _failed(r, s_max)]


def split_failures(seeds):
    """Split each optimizer's runs into the ones the band uses and the ones it drops."""
    return {key: keep_drop(runs) for key, runs in seeds.items()}


def band(runs):
    """Geometric mean of the per-seed MAE with a +-1 sigma band, both taken in log space."""
    step = runs[0]["step"]
    for r in runs[1:]:
        if r["step"].shape != step.shape or not np.array_equal(r["step"], step):
            raise SystemExit("seed runs disagree on the validation step grid")
    mae = np.stack([r["mae"] for r in runs])
    if not np.all(mae > 0):
        raise SystemExit("a seed reported MAE <= 0; the log-space band is undefined")
    if len(runs) < 2:
        raise SystemExit(f"only {len(runs)} seed(s) survived; a band needs at least two")
    log = np.log(mae)
    mu, sigma = log.mean(axis=0), log.std(axis=0, ddof=1)
    return step, np.exp(mu), np.exp(mu - sigma), np.exp(mu + sigma)


def check_consistency(cases):
    """Every case must share the validation grid and the g measure (g = y^2*f, number)."""
    ref = cases[0]
    for c in cases:
        if c["y"].shape != ref["y"].shape or not np.allclose(c["y"], ref["y"], rtol=GRID_RTOL):
            raise SystemExit(f"{c['name']}: y grid differs from {ref['name']}")
        if c["meta"]["g_measure"] != "number":
            raise SystemExit(
                f"{c['name']}: g_measure={c['meta']['g_measure']!r}, expected 'number'"
            )
        if not np.allclose(c["components"].sum(axis=0), c["g"], rtol=1e-9):
            raise SystemExit(f"{c['name']}: mixture components do not sum to g_learned")
        if c["meta"]["seed"] != SEED:
            raise SystemExit(f"{c['name']}: seed={c['meta']['seed']}, expected {SEED}")


def _at_step(history, s_max):
    """Best MAE reached within the first `s_max` iterations."""
    keep = np.nonzero(history["step"] <= s_max)[0]
    return float(history["mae"][keep].min())


def _gmean_at_step(runs, s_max):
    """The ensemble's geometric-mean best MAE -- the number page 2's mean curve ends on."""
    return float(np.exp(np.mean([np.log(_at_step(r, s_max)) for r in runs])))


def _step_time(history):
    """Mean seconds per iteration, past the first (which carries the one-off CUDA warmup)."""
    i = int(np.searchsorted(history["step"], 1))
    return (history["time"][-1] - history["time"][i]) / (history["step"][-1] - history["step"][i])


def summarize(cases, seeds, long_seeds):
    """Console table behind the figure: fit stats, MAE ensembles, and per-step wall-clock."""
    print(f"page 2 window: the first {ITER_REF} iterations of either optimizer")
    print(
        f"{'case':<12} {'seed':>5} {'med|r-1|':>10} {'max|r-1|':>10} "
        f"{'MAE ng':>10} {'MAE adam':>10} {'ratio':>8} {'ms/it ng':>9} {'ms/it adam':>11}"
    )
    for c in cases:
        dev = np.abs(c["g"] / c["g_target"] - 1.0)
        bulk = (c["y"] > 0.3) & (c["y"] < 10.0)
        kept = (
            {k: v[0] for k, v in split_failures(seeds[c["name"]]).items()}
            if c["name"] in seeds
            else None
        )
        if kept:
            ng, ad = (_gmean_at_step(kept[k], ITER_REF) for k in ("natgrad", "adam"))
            tail = (
                f"{ng:>10.2e} {ad:>10.2e} {ad / ng:>7.0f}x "
                f"{1e3 * _step_time(kept['natgrad'][0]):>9.1f} "
                f"{1e3 * _step_time(kept['adam'][0]):>11.1f}"
            )
        else:
            tail = f"{'':>10} {'':>10} {'':>8} {'':>9} {'':>11}"
        print(
            f"{c['name']:<12} {c['meta']['seed']:>5} "
            f"{np.median(dev[bulk]):>10.2e} {dev[bulk].max():>10.2e} {tail}"
        )
    print(f"\nseed ensemble (page 2), best MAE within {ITER_REF} iterations:")
    for name, runs in seeds.items():
        for key, (kept, dropped) in split_failures(runs).items():
            _report_ensemble(name, key, kept, dropped, ITER_REF)
    print(f"\nlong Adam ensemble (page 3), best MAE within {ITER_LONG} iterations:")
    for name, runs in long_seeds.items():
        kept, dropped = keep_drop(runs, ITER_LONG)
        _report_ensemble(name, "adam", kept, dropped, ITER_LONG)
        short = _gmean_at_step(split_failures(seeds[name])["adam"][0], ITER_REF)
        print(
            f"{name:<12} {'':<8} gain over the first {ITER_REF} iterations: "
            f"{short / _gmean_at_step(kept, ITER_LONG):.1f}x  "
            f"({1e3 * _step_time(kept[0]):.1f} ms/it)"
        )


def _report_ensemble(name, key, kept, dropped, s_max):
    """One optimizer's seed spread inside a window, and which seeds the band dropped."""
    best = sorted(_at_step(r, s_max) for r in kept)
    drops = ",".join(str(r["seed"]) for r in dropped) or "-"
    print(
        f"{name:<12} {key:<8} n={len(kept):>2}/{len(kept) + len(dropped):<2} "
        f"gmean {_gmean_at_step(kept, s_max):.2e}  "
        f"best {best[0]:.2e}  worst {best[-1]:.2e}  dropped seeds: {drops}"
    )


def report_limits(cases):
    for c in cases:
        keep = c["y"] <= XLIM[1]
        dev = np.abs(c["g"] / c["g_target"] - 1.0)[keep]
        qs = np.quantile(dev[dev > 0], [0.5, 0.9, 0.99, 1.0])
        clipped = np.mean((dev < DEV_YLIM[0]) | (dev > DEV_YLIM[1]))
        g = c["g"][keep]
        print(
            f"{c['name']:<12} dev q50/q90/q99/max = "
            + " ".join(f"{q:.2e}" for q in qs)
            + f"   outside DEV_YLIM: {clipped:.1%}   g max {g.max():.3f}"
        )


def plot_distribution(cases, file, *, show_target=False):
    fig, (ax, ax_dev) = plt.subplots(
        2,
        1,
        figsize=FIGSIZE,
        sharex=True,
        height_ratios=[3, 1],
        gridspec_kw={"hspace": 0.0},
    )
    for case in cases:
        ax.plot(case["y"], case["g"], color=case["color"], lw=LW, label=case["label"], zorder=3)
        ax_dev.plot(
            case["y"], np.abs(case["g"] / case["g_target"] - 1.0), color=case["color"], lw=LW
        )
    if show_target:
        for case in cases:
            ax.plot(case["y"], case["g_target"], **TARGET_STYLE)

    ax.set_xlim(*XLIM)
    ax.set_ylim(*TOP_YLIM)
    ax.set_ylabel(r"$g(y) = y^2 f(y)$")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="lower"))
    ax.legend(
        loc="upper right",
        frameon=False,
        handlelength=0.9,
        handletextpad=0.4,
        labelspacing=0.25,
        borderpad=0.2,
        borderaxespad=LEGEND_PAD,
    )

    ax_dev.set_yscale("log")
    ax_dev.set_ylim(*DEV_YLIM)
    ax_dev.set_xlabel(XLABEL)
    ax_dev.set_ylabel(r"$|g / g_\mathrm{target} - 1|$")
    ax_dev.set_yticks(DEV_YREF)
    ax_dev.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    for yv in DEV_YREF:
        ax_dev.axhline(yv, color="k", ls="--", lw=0.5, zorder=0)
    ax.yaxis.set_label_coords(YLABEL_X, YLABEL_Y)
    ax_dev.yaxis.set_label_coords(YLABEL_X, YLABEL_Y_DEV)

    save(fig, file, MARGINS)


def plot_loss(cases, seeds, file):
    """Fit error vs iterations: natural gradient (solid) vs Adam (dashed), geometric-mean band."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for case in [c for c in cases if c["name"] in LOSS_CASES]:
        for key, style in (("adam", ADAM_STYLE), ("natgrad", {})):
            kept, _ = split_failures(seeds[case["name"]])[key]
            step, mean, lo, hi = band(kept)
            window = step <= ITER_REF
            ax.fill_between(
                step[window],
                lo[window],
                hi[window],
                color=case["color"],
                alpha=BAND_ALPHA,
                lw=0,
                zorder=1,
            )
            ax.plot(step[window], mean[window], color=case["color"], lw=LW, zorder=3, **style)
    for label, style in (("Adam", ADAM_STYLE), ("natural gradient", {})):
        ax.plot([], [], color="0.35", lw=LW, label=label, **style)
    ax.set_yscale("log")
    ax.set_xlim(0, ITER_REF)
    ax.set_ylim(*MAE_YLIM)
    ax.set_xlabel("iteration")
    ax.set_ylabel(
        r"$\left\langle \left| g - g_\mathrm{target} \right| \right\rangle_{y \sim p(y)}$"
    )
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    ax.legend(
        loc="upper right",
        frameon=False,
        handlelength=1.6,
        handletextpad=0.4,
        labelspacing=0.25,
        borderpad=0.2,
        borderaxespad=LEGEND_PAD,
    )
    save(fig, file, MARGINS)


def plot_loss_long(cases, long_seeds, file):
    """Page 2's Adam arms alone, run out to ITER_LONG on page 2's axes."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for case in [c for c in cases if c["name"] in LOSS_CASES]:
        kept, _ = keep_drop(long_seeds[case["name"]], ITER_LONG)
        step, mean, lo, hi = band(kept)
        window = step <= ITER_LONG
        ax.fill_between(
            step[window],
            lo[window],
            hi[window],
            color=case["color"],
            alpha=BAND_ALPHA,
            lw=0,
            zorder=1,
        )
        ax.plot(
            step[window],
            mean[window],
            color=case["color"],
            lw=LW,
            zorder=3,
            label=case["label"],
            **ADAM_STYLE,
        )
    ax.set_yscale("log")
    ax.set_xlim(0, ITER_LONG)
    ax.set_ylim(*MAE_YLIM)
    ax.set_xlabel("iteration")
    ax.set_ylabel(
        r"$\left\langle \left| g - g_\mathrm{target} \right| \right\rangle_{y \sim p(y)}$"
    )
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))
    # last tick's label would run off the fixed right margin otherwise
    ax.get_xticklabels()[-1].set_horizontalalignment("right")
    ax.set_title("Adam", pad=6)
    ax.legend(
        loc="upper right",
        frameon=False,
        handlelength=1.6,
        handletextpad=0.4,
        labelspacing=0.25,
        borderpad=0.2,
        borderaxespad=LEGEND_PAD,
    )
    save(fig, file, MARGINS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", default=os.path.join(HERE, "equilibrium"))
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument(
        "--target", action="store_true", help="overlay the analytic target (a visual test)"
    )
    ap.add_argument("--limits", action="store_true", help="print the quantiles behind the ylims")
    args = ap.parse_args()

    cases = load_all(args.npz_dir)
    seeds = {name: load_seeds(args.npz_dir, name) for name in LOSS_CASES}
    long_seeds = {name: load_long_seeds(args.npz_dir, name) for name in LOSS_CASES}
    check_consistency(cases)
    summarize(cases, seeds, long_seeds)
    if args.limits:
        report_limits(cases)

    path = os.path.join(args.out_dir, "equilibrium.pdf")
    with PdfPages(path) as file:
        plot_distribution(cases, file, show_target=args.target)
        plot_loss(cases, seeds, file)
        plot_loss_long(cases, long_seeds, file)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
