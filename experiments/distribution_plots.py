"""Shared distribution.pdf / density.pdf page builder: top panel = learned (red) vs reference
(black dashed) with a per-page clock tag, bottom two = log-scale absolute/relative deviation with
fixed decade gridlines and a fixed (1e-7, 1e1) window.

`setpoints` maps clock value -> vals dict (or -> {ip: vals} when multi); vals carries the grid
under `grid_key` plus the learned/reference curves under caller-named keys."""

import numpy as np

YREF = [1e0, 1e-2, 1e-4, 1e-6]  # gridlines on the log deviation panels


def iter_setpoints(setpoints, multi=False):
    # yields (clock, ip, vals); ip is None for the single-species case
    if multi:
        for c, per_species in sorted(setpoints.items()):
            for ip, vals in sorted(per_species.items()):
                yield c, ip, vals
    else:
        for c, vals in sorted(setpoints.items()):
            yield c, None, vals


def setpoint_tag(clock, ip, clock_name="x"):
    tag = f"{clock_name} = {clock:.2e}"
    return tag if ip is None else tag + rf", $p_{ip}$"


def plot_three_panel(
    file,
    setpoints,
    *,
    learned_key,
    true_key,
    labels,
    multi=False,
    grid_key="z",
    xlabel=r"$z = y/T_0$",
    clock_name="x",
    fix_ylim=False,
    log_x=True,
    true_label="true",
):
    """One page per setpoint into the already-open PdfPages `file` (caller owns it). `labels` =
    (ylabel, diff_label, ratio_label); fix_ylim pins the top panel to the reference's O(1) range
    (density pages; f(y) spans decades and autoscales); `true_label` names the reference curve
    ("true" for equilibrium, "BE endpoint" for best)."""
    import matplotlib.pyplot as plt

    ylabel, diff_label, ratio_label = labels
    for clock, ip, vals in iter_setpoints(setpoints, multi=multi):
        z = np.asarray(vals[grid_key])
        learned, true = np.asarray(vals[learned_key]), np.asarray(vals[true_key])
        fig, axs = plt.subplots(
            3,
            1,
            figsize=(5, 5),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.0},
        )
        ax1, ax2, ax3 = axs
        ax1.plot(z, learned, "r-", label="learned")
        ax1.plot(z, true, "k--", label=true_label)
        ax1.set_ylabel(ylabel)
        if fix_ylim:
            ax1.set_ylim(-0.05, float(true.max()) * 1.1)
        ax1.legend(frameon=False, loc=3)
        ax1.text(
            0.95,
            0.95,
            setpoint_tag(clock, ip, clock_name),
            transform=ax1.transAxes,
            ha="right",
            va="top",
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            diff = np.abs(learned - true)
            ratio = np.abs(learned / true - 1)
        for ax, vy, lab in [(ax2, diff, diff_label), (ax3, ratio, ratio_label)]:
            ax.set_yscale("log")
            ax.plot(z, vy, "r-")
            ax.set_ylabel(lab)
            ax.set_yticks(YREF)
            for yv in YREF:
                ax.axhline(yv, color="k", ls="--", lw=0.5)
            # fixed window so pages are comparable across runs -- but it CLIPS both ways, so a
            # curve pinned to the top edge means "off the scale", not "at 10"
            ax.set_ylim(1e-7, 1e1)
        if log_x:
            ax3.set_xscale("log")
        ax3.set_xlabel(xlabel)
        fig.savefig(file, format="pdf")
        plt.close(fig)
