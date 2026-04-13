"""Basic plotting functions."""

import matplotlib.pyplot as plt
import numpy as np


def plot_training_metric(
    file, metrics, metric_label, rightmetric=None, rightlabel=None, labels=None, logy=False
):
    labels = [None for _ in range(len(metrics))] if labels is None else labels
    assert len(metrics) == len(labels)
    fig, ax = plt.subplots()
    for metric, label in zip(metrics, labels, strict=True):
        iterations = range(1, len(metrics) + 1)
        if len(metric) == len(iterations):
            its = iterations
        elif len(metric) > 0:
            frac = max(len(m) for m in metrics) / len(metric)
            its = np.arange(1, len(metric) + 1) * frac
        else:
            continue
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
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(file, format="pdf", bbox_inches="tight")
    plt.close()


def plot_2d(
    file, xs, ys, xlabel=None, ylabel=None, labels=None, title=None, logx=False, logy=False
):
    assert len(xs) == len(ys)
    labels = [None for _ in range(len(xs))] if labels is None else labels
    fig, ax = plt.subplots()
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    for x, y, label in zip(xs, ys, labels, strict=True):
        ax.plot(x, y, label=label)
    ax.text(0.95, 0.95, title, transform=ax.transAxes, ha="right", va="top")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, loc=2)
    fig.savefig(file, format="pdf")
    plt.close()
