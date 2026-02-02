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
            for step, vals in plot_dict["val_tracking"].items():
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

    if cfg.evaluation.track_prob and cfg.train:
        filename = f"{plot_path}/mixture.pdf"
        with PdfPages(filename) as file:
            import matplotlib.pyplot as plt

            for step, vals in plot_dict["val_tracking"].items():
                weights = cfg.particle0.generator_kwargs.n_dist * vals["weights"]

                fig, ax = plt.subplots(1, 1, figsize=(5, 4))
                ax.scatter(vals["concentration"], vals["rate"], s=weights, alpha=0.5)
                ax.set_xlabel(r"$\alpha$")
                ax.set_ylabel(r"$\lambda$")
                ax.set_xlim(0, 5)
                ax.set_ylim(0, 2)
                ax.grid()
                ax.text(
                    0.95,
                    0.95,
                    f"iteration {step + 1}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                )
                plt.savefig(file, format="pdf")
                plt.close()

        filename = f"{plot_path}/mixture_hist.pdf"
        with PdfPages(filename) as file:
            import matplotlib.pyplot as plt

            xrange = [0, 5]
            yrange = [0, 2]

            for step, vals in plot_dict["val_tracking"].items():
                fig, ax = plt.subplots(1, 1, figsize=(5, 4))
                hist = ax.hist2d(
                    vals["concentration"],
                    vals["rate"],
                    weights=vals["weights"],
                    bins=20,
                    range=[xrange, yrange],
                    cmap="Oranges",
                    vmin=0,
                    vmax=1,
                )
                for mesh in hist[3].get_children():
                    mesh.set_linestyle("none")
                ax.set_xlabel(r"$\alpha$")
                ax.set_ylabel(r"$\lambda$")
                ax.set_xlim(xrange)
                ax.set_ylim(yrange)
                ax.text(
                    0.95,
                    0.95,
                    f"iteration {step + 1}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                )
                fig.colorbar(hist[3], ax=ax, label="Sum of weights")
                plt.savefig(file, format="pdf")
                plt.close()


def get_y_test():
    return 10 ** torch.linspace(-2, 2, 100000)
