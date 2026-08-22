"""Basic plotting functions and the pages every marching experiment renders the same way."""

import numpy as np

from experiments.march import stepping_refs


def save_page(fig, file):
    """Write `fig` as one page of the open PdfPages `file` and close it."""
    import matplotlib.pyplot as plt

    fig.savefig(file, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_pretraining(plot_path, plot_dict, metric_label="Pretrain loss"):
    """pretraining.pdf: the loss curves against the lr, then one page per training metric."""
    from matplotlib.backends.backend_pdf import PdfPages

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


def plot_stepping(cfg, plot_path, plot_dict, extra_pages=None):
    """stepping.pdf: the per-ODE-step diagnostics via Telemetry.plot; also persists telemetry.npz."""
    from matplotlib.backends.backend_pdf import PdfPages

    tel = plot_dict["telemetry"]
    tel.save_npz(f"{plot_path}/telemetry.npz")
    with PdfPages(f"{plot_path}/stepping.pdf") as file:
        tel.plot(file, refs=stepping_refs(cfg))
        if extra_pages is not None:
            extra_pages(file, plot_dict)


def plot_common(cfg, plot_path, plot_dict, *, metric_label="Pretrain loss", extra_pages=None):
    """The two training files every marching experiment renders the same way."""
    if plot_dict["train_loss"]:
        plot_pretraining(plot_path, plot_dict, metric_label)
    plot_stepping(cfg, plot_path, plot_dict, extra_pages=extra_pages)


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
    where it was measured -- there is no rescaling, because stretching a validation curve onto the
    training curve's span puts every point one interval off."""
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
