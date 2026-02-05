import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from pdf2image import convert_from_path

from experiments.plots import plot_training_metric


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
                logy=not cfg.collision.heteroscedastic,
            )
            plot_training_metric(
                file=file,
                metrics=[plot_dict["grad_norm"]],
                metric_label="Gradient norm",
                logy=True,
            )
            plot_training_metric(
                file=file,
                metrics=[plot_dict["train_loss_grad"]],
                metric_label="Loss_grad",
                labels=["train"],
                rightmetric=plot_dict["train_lr"],
                rightlabel="Learning rate",
                logy=not cfg.collision.heteroscedastic,
            )
            for key in plot_dict["train_metrics"].keys():
                plot_training_metric(
                    file=file,
                    metrics=[plot_dict["train_metrics"][key], plot_dict["val_metrics"][key]],
                    metric_label=key,
                    labels=["train", "val"],
                    logy=key in ["mse", "mean_abs", "std"],
                )

    if cfg.evaluation.track_prob and cfg.train:
        filename = f"{plot_path}/probs.pdf"
        y = get_y_test().cpu()
        with PdfPages(filename) as file:
            for step, vals in reversed(plot_dict["val_tracker"].items()):
                prob_learned, prob_true = vals["prob_learned"], vals["prob_true"]

                fig, axs = plt.subplots(
                    3,
                    1,
                    figsize=(5, 5),
                    sharex=True,
                    gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.00},
                )
                ax1, ax2, ax3 = axs
                ax1.plot(y, prob_learned, "r-", label="learned")
                ax1.plot(y, prob_true, "k--", label="true")
                ax1.set_ylabel(r"$p(y)$")
                ax1.set_ylim(-0.05, prob_true.max() * 1.1)
                ax1.legend(frameon=False, loc=3)
                ax1.text(
                    0.95,
                    0.95,
                    f"iteration {step + 1}",
                    transform=ax1.transAxes,
                    ha="right",
                    va="top",
                )

                diff = (prob_learned - prob_true).abs()
                ax2.set_yscale("log")
                ax2.plot(y, diff, "r-")
                ax2.plot(y, y * 0, "k--")
                ax2.set_ylabel(r"$|p_\mathrm{NN} - p_\mathrm{BE}|$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax2.set_yticks(yvals)
                for yval in yvals:
                    ax2.plot(y, y * 0 + yval, "k--", lw=0.5)
                ax2.set_ylim(1e-7, 1e1)

                ratio = prob_learned / prob_true
                ax3.set_yscale("log")
                ax3.plot(y, torch.abs(ratio - 1), "r-")
                ax3.set_ylabel(r"$|p_\mathrm{NN}/p_\mathrm{BE}-1|$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax3.set_yticks(yvals)
                for yval in yvals:
                    ax3.plot(y, y * 0 + yval, "k--", lw=0.5)
                ax3.set_ylim(1e-7, 1e1)

                ax3.set_xscale("log")
                ax3.set_xlabel(r"$y$")
                fig.savefig(file, format="pdf")
                plt.close()

        filename = f"{plot_path}/mixture.pdf"
        with PdfPages(filename) as file:
            for step, vals in reversed(plot_dict["val_tracker"].items()):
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

    if cfg.evaluation.track_prob and cfg.plotting.gifs and cfg.train:
        for file in ["probs", "mixture"]:
            pdf_path = f"{cfg.run_dir}/plots_{cfg.run_idx}/{file}.pdf"
            mp4_path = f"{cfg.run_dir}/plots_{cfg.run_idx}/{file}.mp4"

            images = convert_from_path(pdf_path)
            fps = min(10, max(1, len(images) / 10))

            with imageio.get_writer(mp4_path, fps=fps) as writer:
                for im in reversed(images):
                    writer.append_data(np.asarray(im.convert("RGB")))


def get_y_test():
    return 10 ** torch.linspace(-2, 2, 100000)
