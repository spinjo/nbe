"""neff freeze-out plots. Each panel is guarded on its data being present."""

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from experiments.plots import plot_training_metric


def plotter(cfg, plot_path, plot_dict):
    if cfg.train and plot_dict.get("train_loss"):
        _plot_training(plot_path, plot_dict)
    if plot_dict.get("march_logx"):
        _plot_freezeout(plot_path, plot_dict)
        _plot_march(plot_path, plot_dict)
    if plot_dict.get("eval_x"):
        _plot_collision_vs_x(plot_path, plot_dict)
    snaps = plot_dict.get("y2f_snapshots") or {}
    if snaps.get("snaps"):
        _plot_y2f_snapshots(plot_path, snaps)


def _plot_training(plot_path, plot_dict):
    with PdfPages(f"{plot_path}/training.pdf") as file:
        plot_training_metric(
            file=file,
            metrics=[plot_dict["train_loss"], plot_dict["val_loss"]],
            metric_label="Pretrain loss",
            labels=["train", "val"],
            rightmetric=plot_dict["train_lr"],
            rightlabel="Learning rate",
            logy=True,
        )
        for key, vals in plot_dict.get("train_metrics", {}).items():
            if len(vals):
                plot_training_metric(file=file, metrics=[vals], metric_label=key, labels=[key])


def _plot_freezeout(plot_path, plot_dict):
    # n(x), n_eq(x) and the ratio n/n_eq; march_n/n_eq are flat lists or lists-of-lists (per species)
    x = [math.exp(lx) for lx in plot_dict["march_logx"]]
    n, n_eq = plot_dict["march_n"], plot_dict["march_n_eq"]
    multi = bool(n) and isinstance(n[0], (list, tuple))
    series = list(zip(n, n_eq, strict=True)) if multi else [(n, n_eq)]
    cmap = plt.get_cmap("tab10")
    with PdfPages(f"{plot_path}/freezeout.pdf") as file:
        fig, ax = plt.subplots()
        ax.set_xscale("log")
        ax.set_yscale("log")
        for i, (ni, neqi) in enumerate(series):
            nlabel = rf"$n_{i}$" if multi else r"$n$ (learned)"
            eqlabel = rf"$n_{{{i},\mathrm{{eq}}}}$" if multi else r"$n_\mathrm{eq}$"
            ax.plot(x, ni, "-o", ms=3, color=cmap(i), label=nlabel)
            ax.plot(x, neqi, "--", color=cmap(i), label=eqlabel)
        ax.set_xlabel(r"$x$ (freeze-out clock)")
        ax.set_ylabel("number density")
        ax.legend(frameon=False, fontsize=7)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close()

        fig, ax = plt.subplots()
        ax.set_xscale("log")
        for i, (ni, neqi) in enumerate(series):
            ratio = [a / b for a, b in zip(ni, neqi, strict=True)]
            ax.plot(x, ratio, "-o", ms=3, color=cmap(i), label=(rf"$p_{i}$" if multi else None))
        ax.axhline(1.0, color="k", ls="--", lw=0.5)
        ax.set_xlabel(r"$x$ (freeze-out clock)")
        ax.set_ylabel(r"$n / n_\mathrm{eq}$")
        if multi:
            ax.legend(frameon=False, fontsize=7)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close()


def _plot_march(plot_path, plot_dict):
    # per-step Picard diagnostics vs logx: normalized fit residual + iteration count
    logx = plot_dict["march_logx"]
    fres, iters, conv = (
        plot_dict["march_fres"],
        plot_dict["march_iters"],
        plot_dict["march_converged"],
    )
    with PdfPages(f"{plot_path}/march.pdf") as file:
        fig, ax = plt.subplots()
        ax.set_yscale("log")
        ax.plot(logx, fres, "b-o", ms=3)
        bad = [(lx, v) for lx, v, c in zip(logx, fres, conv, strict=True) if not c]
        if bad:
            ax.plot([b[0] for b in bad], [b[1] for b in bad], "rx", ms=8, label="not converged")
            ax.legend(frameon=False)
        ax.axhline(1.0, color="k", ls="--", lw=0.5)  # 1 = residual at the noise/tol floor
        ax.set_xlabel(r"$\log x$")
        ax.set_ylabel("fres (normalized fit residual)")
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close()

        fig, ax = plt.subplots()
        ax.plot(logx, iters, "g-o", ms=3)
        ax.set_xlabel(r"$\log x$")
        ax.set_ylabel("Picard iterations")
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close()


def _plot_collision_vs_x(plot_path, plot_dict):
    # per-x Boltzmann residual <|C/H|> from the evaluation walk (per species)
    x, coll, std = plot_dict["eval_x"], plot_dict["eval_coll"], plot_dict["eval_coll_std"]
    multi = bool(coll) and isinstance(coll[0], (list, tuple))
    series = list(zip(coll, std, strict=True)) if multi else [(coll, std)]
    cmap = plt.get_cmap("tab10")
    with PdfPages(f"{plot_path}/collision_vs_x.pdf") as file:
        fig, ax = plt.subplots()
        ax.set_xscale("log")
        ax.set_yscale("log")
        for i, (ci, si) in enumerate(series):
            color = cmap(i) if multi else "m"
            ax.errorbar(
                x,
                ci,
                yerr=si,
                fmt="-o",
                ms=3,
                capsize=2,
                color=color,
                label=(rf"$p_{i}$" if multi else None),
            )
        ax.set_xlabel(r"$x$ (freeze-out clock)")
        ax.set_ylabel(r"$\langle |C/H| \rangle$")
        if multi:
            ax.legend(frameon=False, fontsize=7)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close()


def _plot_y2f_snapshots(plot_path, snaps):
    # learned y^2*f at a few x overlaid with the x0 equilibrium target
    y = np.asarray(snaps["y"])
    with PdfPages(f"{plot_path}/y2f_snapshots.pdf") as file:
        fig, ax = plt.subplots()
        ax.set_xscale("log")
        for x, g in sorted(snaps["snaps"].items()):
            ax.plot(y, np.asarray(g), label=f"x={x:.2e}")
        ax.plot(y, np.asarray(snaps["equilibrium"]), "k--", label="equilibrium (x0)")
        ax.set_xlabel(r"$y$")
        ax.set_ylabel(r"$y^2 f(y)$")
        ax.legend(frameon=False, fontsize=7)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close()
