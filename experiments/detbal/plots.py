import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from pdf2image import convert_from_path

from experiments.logger import LOGGER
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
                logy=not cfg.bath.heteroscedastic,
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
                logy=not cfg.bath.heteroscedastic,
            )
            for key in plot_dict["train_metrics"].keys():
                plot_training_metric(
                    file=file,
                    metrics=[plot_dict["train_metrics"][key], plot_dict["val_metrics"][key]],
                    metric_label=key,
                    labels=["train", "val"],
                    logy=key
                    in [
                        "mse",
                        "mean_abs",
                        "std",
                        "loss_boundary",
                        "absdev_eta_density",
                        "absdev_number_density",
                        "absdev_pressure_density",
                        "absdev_energy_density",
                    ],
                )

    if cfg.evaluation.track_prob and cfg.train:
        filename = f"{plot_path}/distribution.pdf"
        with PdfPages(filename) as file:
            for step, vals in reversed(plot_dict["val_tracker"].items()):
                y = get_y_test().cpu()
                f_learned, f_true = vals["f_learned"], vals["f_true"]

                fig, axs = plt.subplots(
                    3,
                    1,
                    figsize=(5, 5),
                    sharex=True,
                    gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.00},
                )
                ax1, ax2, ax3 = axs
                ax1.plot(y, f_learned, "r-", label="learned")
                ax1.plot(y, f_true, "k--", label="true")
                ax1.set_ylabel(r"$f(y)$")
                ax1.legend(frameon=False, loc=3)
                ax1.text(
                    0.95,
                    0.95,
                    f"iteration {step}",
                    transform=ax1.transAxes,
                    ha="right",
                    va="top",
                )

                diff = (f_learned - f_true).abs()
                ax2.set_yscale("log")
                ax2.plot(y, diff, "r-")
                ax2.plot(y, y * 0, "k--")
                ax2.set_ylabel(r"$|f_\mathrm{NN} - f_\mathrm{equi}|$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax2.set_yticks(yvals)
                for yval in yvals:
                    ax2.plot(y, y * 0 + yval, "k--", lw=0.5)
                ax2.set_ylim(1e-7, 1e1)

                ratio = f_learned / f_true
                ax3.set_yscale("log")
                ax3.plot(y, torch.abs(ratio - 1), "r-")
                ax3.set_ylabel(r"$|f_\mathrm{NN}/f_\mathrm{equi}-1|$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax3.set_yticks(yvals)
                for yval in yvals:
                    ax3.plot(y, y * 0 + yval, "k--", lw=0.5)
                ax3.set_ylim(1e-7, 1e1)

                ax3.set_xscale("log")
                ax3.set_xlabel(r"$y$")
                fig.savefig(file, format="pdf")
                plt.close()

    if cfg.evaluation.track_prob and cfg.train:
        filename = f"{plot_path}/density.pdf"
        with PdfPages(filename) as file:
            for step, vals in reversed(plot_dict["val_tracker"].items()):
                y = get_y_test().cpu()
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
                    f"iteration {step}",
                    transform=ax1.transAxes,
                    ha="right",
                    va="top",
                )

                diff = (prob_learned - prob_true).abs()
                ax2.set_yscale("log")
                ax2.plot(y, diff, "r-")
                ax2.plot(y, y * 0, "k--")
                ax2.set_ylabel(r"$|p_\mathrm{NN} - p_\mathrm{equi}|$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax2.set_yticks(yvals)
                for yval in yvals:
                    ax2.plot(y, y * 0 + yval, "k--", lw=0.5)
                ax2.set_ylim(1e-7, 1e1)

                ratio = prob_learned / prob_true
                ax3.set_yscale("log")
                ax3.plot(y, torch.abs(ratio - 1), "r-")
                ax3.set_ylabel(r"$|p_\mathrm{NN}/p_\mathrm{equi}-1|$")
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
                y = get_y_test().cpu()
                weights = cfg.particle0.generator_kwargs.n_dist * vals["weights"]

                fig, ax = plt.subplots(1, 1, figsize=(5, 4))
                ax.scatter(vals["concentration"], vals["rate"], s=weights, alpha=0.5)
                ax.set_xlabel(r"$\alpha$")
                ax.set_ylabel(r"$\lambda$")
                ax.set_xlim(0, 5)
                ax.set_ylim(0, 5)
                ax.grid()
                ax.text(
                    0.95,
                    0.95,
                    f"iteration {step}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                )
                plt.savefig(file, format="pdf")
                plt.close()

        filename = f"{plot_path}/phi_check_log.pdf"
        with PdfPages(filename) as file:
            for step, vals in reversed(plot_dict["val_tracker"].items()):
                y = get_y_test().cpu()
                f_learned = vals["f_learned"]

                sign = 1 if cfg.particle0.is_boson else -1
                Phi_learned = torch.log((1 + sign * f_learned) / f_learned)
                energy = (y**2 + (1 * cfg.particle0.mass) ** 2).sqrt()  # x = 1
                slope, intercept, wrmse = least_squares_linear_fit(energy, Phi_learned)
                Phi_fit = slope * energy + intercept
                temperature = 1 / slope
                chem_potential = intercept * temperature
                if step == "final":
                    LOGGER.info(
                        f"Log fit: T={temperature:.4e}, mu={chem_potential:.4f}, wrmse={wrmse:.4f}"
                    )

                fig, axs = plt.subplots(
                    3,
                    1,
                    figsize=(5, 5),
                    sharex=True,
                    gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.00},
                )
                ax1, ax2, ax3 = axs
                ax1.set_xscale("log")
                ax1.set_yscale("log")
                ax1.plot(energy, Phi_learned.abs(), "r-", label="learned")
                ax1.plot(energy, Phi_fit.abs(), "k--", label="fit")
                ax1.set_ylabel(r"$\Phi = -\log \frac{f}{1\pm f} = \frac{E + \mu}{T}$")
                ax1.legend(frameon=False, loc=4)
                ax1.text(
                    0.95,
                    0.95,
                    f"iteration {step}",
                    transform=ax1.transAxes,
                    ha="right",
                    va="top",
                )
                ax1.text(
                    0.05,
                    0.95,
                    rf"$T$ = {temperature:>10.4e}"
                    "\n"
                    rf"$\mu$ = {chem_potential:>10.4e}"
                    "\n"
                    rf"$\Delta_\Phi$ = {wrmse:>10.4e}",
                    transform=ax1.transAxes,
                    ha="left",
                    va="top",
                )

                diff = Phi_learned - Phi_fit
                ax2.set_yscale("log")
                ax2.plot(energy, diff.abs(), "r-")
                ax2.set_ylabel(r"$|\Phi_\mathrm{NN}-\Phi_\mathrm{fit}|$")
                ax2.set_xlabel(r"$E$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax2.set_yticks(yvals)
                for yval in yvals:
                    ax2.plot(y, y * 0 + yval, "k--", lw=0.5)
                ax2.set_ylim(1e-7, 1e1)

                ratio = diff / Phi_learned
                ax3.set_yscale("log")
                ax3.plot(energy, ratio.abs(), "r-")
                ax3.set_ylabel(r"$\frac{|\Phi_\mathrm{NN}-\Phi_\mathrm{fit}|}{|\Phi_\mathrm{NN}|}$")
                ax3.set_xlabel(r"$E$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax3.set_yticks(yvals)
                for yval in yvals:
                    ax3.plot(y, y * 0 + yval, "k--", lw=0.5)
                ax3.set_ylim(1e-7, 1e1)
                fig.savefig(file, format="pdf")
                plt.close()

        filename = f"{plot_path}/phi_check_linear.pdf"
        with PdfPages(filename) as file:
            for step, vals in reversed(plot_dict["val_tracker"].items()):
                y = get_y_test().cpu()
                yrange = [0, 10]
                mask = y < yrange[1]
                y = y[mask]
                f_learned = vals["f_learned"][mask]

                sign = 1 if cfg.particle0.is_boson else -1
                Phi_learned = -torch.log(f_learned / (1 + sign * f_learned))
                energy = (y**2 + (1 * cfg.particle0.mass) ** 2).sqrt()  # x = 1
                slope, intercept, wrmse = least_squares_linear_fit(energy, Phi_learned)
                Phi_fit = slope * energy + intercept
                temperature = 1 / slope
                chem_potential = intercept * temperature
                if step == "final":
                    LOGGER.info(
                        f"Linear fit: T={temperature:.4e}, mu={chem_potential:.4f}, wrmse={wrmse:.4f}"
                    )

                fig, axs = plt.subplots(
                    3,
                    1,
                    figsize=(5, 5),
                    sharex=True,
                    gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.00},
                )
                ax1, ax2, ax3 = axs
                ax1.plot(energy, Phi_learned, "r-", label="learned")
                ax1.plot(energy, Phi_fit, "k--", label="fit")
                ax1.set_ylabel(r"$\Phi = -\log \frac{f}{1\pm f} = \frac{E + \mu}{T}$")
                ax1.legend(frameon=False, loc=4)
                ax1.text(
                    0.95,
                    0.95,
                    f"iteration {step}",
                    transform=ax1.transAxes,
                    ha="right",
                    va="top",
                )
                ax1.text(
                    0.05,
                    0.95,
                    rf"$T$ = {temperature:>10.4e}"
                    "\n"
                    rf"$\mu$ = {chem_potential:>10.4e}"
                    "\n"
                    rf"$\Delta_\Phi$ = {wrmse:>10.4e}",
                    transform=ax1.transAxes,
                    ha="left",
                    va="top",
                )

                diff = Phi_learned - Phi_fit
                ax2.set_yscale("log")
                ax2.plot(energy, diff.abs(), "r-")
                ax2.set_ylabel(r"$|\Phi_\mathrm{NN}-\Phi_\mathrm{fit}|$")
                ax2.set_xlabel(r"$E$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax2.set_yticks(yvals)
                for yval in yvals:
                    ax2.plot(y, y * 0 + yval, "k--", lw=0.5)
                ax2.set_ylim(1e-7, 1e1)

                ratio = diff / Phi_learned
                ax3.set_yscale("log")
                ax3.plot(energy, ratio.abs(), "r-")
                ax3.set_ylabel(r"$\frac{|\Phi_\mathrm{NN}-\Phi_\mathrm{fit}|}{|\Phi_\mathrm{NN}|}$")
                ax3.set_xlabel(r"$E$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax3.set_yticks(yvals)
                for yval in yvals:
                    ax3.plot(y, y * 0 + yval, "k--", lw=0.5)
                ax3.set_ylim(1e-7, 1e1)
                fig.savefig(file, format="pdf")
                plt.close()

    if cfg.evaluation.track_prob and cfg.plotting.gifs and cfg.train:
        for file in ["distribution", "density", "mixture", "phi_check_log", "phi_check_linear"]:
            pdf_path = f"{cfg.run_dir}/plots_{cfg.run_idx}/{file}.pdf"
            mp4_path = f"{cfg.run_dir}/plots_{cfg.run_idx}/{file}.mp4"

            images = convert_from_path(pdf_path)
            fps = min(10, max(1, len(images) / 10))

            with imageio.get_writer(mp4_path, fps=fps) as writer:
                for im in reversed(images):
                    writer.append_data(np.asarray(im.convert("RGB")))


def get_y_test():
    return 10 ** torch.linspace(-2, 2, 100000)


def least_squares_linear_fit(x, y):
    # closed-form solution for linear fit, using log-weights in x-space
    diff = x.diff(dim=-1) / 2
    w = 1 / torch.cat([diff, diff[..., [-1]]], dim=-1)
    W = w.sum(dim=-1)
    Sx = (w * x).sum(dim=-1)
    Sy = (w * y).sum(dim=-1)
    Sxx = (w * x**2).sum(dim=-1)
    Sxy = (w * x * y).sum(dim=-1)
    slope = (W * Sxy - Sx * Sy) / (W * Sxx - Sx**2)
    intercept = (Sy - slope * Sx) / W

    yhat = slope.unsqueeze(-1) * x + intercept.unsqueeze(-1)
    wrmse = torch.sqrt(torch.sum(w * (y - yhat) ** 2, dim=-1) / W)
    return slope, intercept, wrmse
