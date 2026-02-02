import torch
from matplotlib.backends.backend_pdf import PdfPages

from experiments.plots import plot_2d, plot_training_metric


def plotter(cfg, plot_path, plot_dict):
    if cfg.plotting.loss and cfg.train:
        filename = f"{plot_path}/training.pdf"
        with PdfPages(filename) as file:
            plot_training_metric(
                file=file,
                metrics=[plot_dict["train_loss"], plot_dict["val_loss"]],
                metric_label="Loss",
                labels=["train", "val"],
                rightmetric=plot_dict["train_lr"],
                rightlabel="Learning rate",
                logy=not cfg.training.heteroscedastic,
            )
            plot_training_metric(
                file=file,
                metrics=[plot_dict["grad_norm"]],
                metric_label="Gradient norm",
                logy=True,
            )
            for key in plot_dict["train_metrics"].keys():
                plot_training_metric(
                    file=file,
                    metrics=[plot_dict["train_metrics"][key], plot_dict["val_metrics"][key]],
                    metric_label=key,
                    labels=["train", "val"],
                    logy=key in ["mse", "mean_abs", "std"],
                )

    if cfg.evaluation.track_prob and cfg.plotting.plot_prob and cfg.train:
        filename = f"{plot_path}/probs.pdf"
        y = get_y_test().cpu()
        with PdfPages(filename) as file:
            for step, vals in plot_dict["val_probs"].items():
                prob_learned, prob_true = vals["prob_learned"], vals["prob_true"]
                plot_2d(
                    file=file,
                    xs=[y, y],
                    ys=[prob_learned, prob_true],
                    xlabel=r"$y$",
                    ylabel=r"$p(y)$",
                    title=f"iteration {step + 1}",
                    labels=["learned", "true"],
                    logx=True,
                )


def get_y_test():
    return 10 ** torch.linspace(-2, 2, 100000)
