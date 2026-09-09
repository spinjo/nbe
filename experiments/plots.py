"""Basic plotting functions and the pages every marching experiment renders the same way."""

import numpy as np

from beans.telemetry_plots import plot_stepping


def _stepping_refs(cfg):
    """Guide-line reference values for stepping.pdf (dt floor/ceiling, pi tol, cfl guard) pulled
    from cfg -- telemetry itself never reads cfg."""
    ev = cfg.evolution
    # "all" moves number between species, so a per-species unit line would assert a law it lacks
    procs = cfg.model.processes if "processes" in cfg.model else None
    return {
        "dlogx_min": ev.dlogx_min,
        "dlogx_max": ev.dlogx_max,
        "pi_tol": float(ev.pi.tol) if ev.step_control == "pi" else None,
        "cfl_guard": ev.cfl_guard,
        "n_species_unit": None if procs == "all" else 1.0,
    }


def save_page(fig, file):
    """Write `fig` as one page of the open PdfPages `file` and close it."""
    import matplotlib.pyplot as plt

    fig.savefig(file, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_common(cfg, plot_path, plot_dict, *, metric_label="Pretrain loss", extra_pages=None):
    """The two training files every marching experiment renders the same way: pretraining.pdf (the
    loss curves against the lr, then one page per training metric) and stepping.pdf (the
    per-ODE-step diagnostics), which also persists telemetry.npz."""
    from matplotlib.backends.backend_pdf import PdfPages

    if plot_dict["train_loss"]:
        with PdfPages(f"{plot_path}/pretraining.pdf") as file:
            plot_training_metric(
                file=file,
                metrics=[plot_dict["train_loss"], plot_dict["val_loss"]],
                xs=[None, plot_dict["val_step"]],
                metric_label=metric_label,
                labels=["train", "val"],
                rightmetric=plot_dict["train_lr"],
                rightlabel="Learning rate",
                logy=True,
            )
            for key, vals in plot_dict["train_metrics"].items():
                if len(vals):
                    plot_training_metric(file=file, metrics=[vals], metric_label=key, labels=[key])

    tel = plot_dict["telemetry"]
    tel.save_npz(f"{plot_path}/telemetry.npz")
    with PdfPages(f"{plot_path}/stepping.pdf") as file:
        plot_stepping(tel, file, _stepping_refs(cfg))
        if extra_pages is not None:
            extra_pages(file, plot_dict)


def plot_training_metric(
    file,
    metrics,
    metric_label,
    rightmetric=None,
    rightlabel=None,
    labels=None,
    logy=False,
    xs=None,
):
    """Training curves against the iteration axis.

    `xs` gives each series its own abscissa (pass val_metrics["step"] for a curve recorded every
    validate_interval steps). Without it a shorter series is drawn at its own indices, i.e. NOT
    where it was measured."""
    import matplotlib.pyplot as plt

    labels = [None for _ in range(len(metrics))] if labels is None else labels
    assert len(metrics) == len(labels)
    xs = [None] * len(metrics) if xs is None else xs
    assert len(metrics) == len(xs)
    fig, ax = plt.subplots()
    for metric, label, x in zip(metrics, labels, xs, strict=True):
        if len(metric) == 0:
            continue
        its = np.arange(1, len(metric) + 1) if x is None else np.asarray(x)
        if len(its) != len(metric):
            raise ValueError(
                f"plot_training_metric: series {label!r} has {len(metric)} points but "
                f"{len(its)} abscissae"
            )
        metric = np.where(np.isfinite(metric), metric, np.nan)
        ax.plot(its, metric, label=label)

    if logy:
        ax.set_yscale("log")
    if rightmetric is not None:
        axright = ax.twinx()
        iterations = range(1, len(rightmetric) + 1)
        axright.plot(
            iterations, np.where(np.isfinite(rightmetric), rightmetric, np.nan), color="crimson"
        )
        axright.set_ylabel(rightlabel)
    ax.set_ylabel(metric_label)
    ax.set_xlabel("Number of iterations")
    if ax.get_legend_handles_labels()[1]:  # a label-less call would warn "No artists with labels"
        ax.legend(frameon=False, loc="upper right")
    save_page(fig, file)
