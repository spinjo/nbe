"""Basic plotting functions."""

import numpy as np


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
    fig.savefig(file, format="pdf", bbox_inches="tight")
    plt.close(fig)
