import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from pdf2image import convert_from_path

from experiments.logger import LOGGER
from experiments.plots import plot_training_metric
from experiments.utils import least_squares_linear_fit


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
                        "loss_main_simple",
                        "mse",
                        "mean_abs",
                        "std",
                        "loss_boundary_simple",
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
                z = get_z_test().cpu()
                f_learned, f_true = vals["f_learned"], vals["f_true"]

                fig, axs = plt.subplots(
                    3,
                    1,
                    figsize=(5, 5),
                    sharex=True,
                    gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.00},
                )
                ax1, ax2, ax3 = axs
                ax1.plot(z, f_learned, "r-", label="learned")
                ax1.plot(z, f_true, "k--", label="true")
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
                ax2.plot(z, diff, "r-")
                ax2.plot(z, z * 0, "k--")
                ax2.set_ylabel(r"$|f_\mathrm{NN} - f_\mathrm{equi}|$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax2.set_yticks(yvals)
                for yval in yvals:
                    ax2.plot(z, z * 0 + yval, "k--", lw=0.5)
                ax2.set_ylim(1e-7, 1e1)

                ratio = f_learned / f_true
                ax3.set_yscale("log")
                ax3.plot(z, torch.abs(ratio - 1), "r-")
                ax3.set_ylabel(r"$|f_\mathrm{NN}/f_\mathrm{equi}-1|$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax3.set_yticks(yvals)
                for yval in yvals:
                    ax3.plot(z, z * 0 + yval, "k--", lw=0.5)
                ax3.set_ylim(1e-7, 1e1)

                ax3.set_xscale("log")
                ax3.set_xlabel(r"$z = y/T_0$")
                fig.savefig(file, format="pdf")
                plt.close()

    if cfg.evaluation.track_prob and cfg.train:
        filename = f"{plot_path}/density.pdf"
        with PdfPages(filename) as file:
            for step, vals in reversed(plot_dict["val_tracker"].items()):
                z = get_z_test().cpu()
                prob_learned, prob_true = vals["prob_learned"], vals["prob_true"]

                fig, axs = plt.subplots(
                    3,
                    1,
                    figsize=(5, 5),
                    sharex=True,
                    gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.00},
                )
                ax1, ax2, ax3 = axs
                ax1.plot(z, prob_learned, "r-", label="learned")
                ax1.plot(z, prob_true, "k--", label="true")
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
                ax2.plot(z, diff, "r-")
                ax2.plot(z, z * 0, "k--")
                ax2.set_ylabel(r"$|p_\mathrm{NN} - p_\mathrm{equi}|$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax2.set_yticks(yvals)
                for yval in yvals:
                    ax2.plot(z, z * 0 + yval, "k--", lw=0.5)
                ax2.set_ylim(1e-7, 1e1)

                ratio = prob_learned / prob_true
                ax3.set_yscale("log")
                ax3.plot(z, torch.abs(ratio - 1), "r-")
                ax3.set_ylabel(r"$|p_\mathrm{NN}/p_\mathrm{equi}-1|$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax3.set_yticks(yvals)
                for yval in yvals:
                    ax3.plot(z, z * 0 + yval, "k--", lw=0.5)
                ax3.set_ylim(1e-7, 1e1)

                ax3.set_xscale("log")
                ax3.set_xlabel(r"$z = y/T_0$")
                fig.savefig(file, format="pdf")
                plt.close()

        filename = f"{plot_path}/mixture.pdf"
        with PdfPages(filename) as file:
            for step, vals in reversed(plot_dict["val_tracker"].items()):
                weights_lin = cfg.particle0.generator_kwargs.n_dist * vals["weights_lin"]
                weights_sq = cfg.particle0.generator_kwargs.n_dist * vals["weights_sq"]

                fig, ax = plt.subplots(1, 1, figsize=(5, 4))
                ax.scatter(
                    vals["conc_lin"],
                    vals["rate_lin"],
                    s=weights_lin,
                    c="r",
                    alpha=0.5,
                    label=r"$\gamma (z|\alpha, \lambda)$ terms",
                )
                ax.scatter(
                    vals["conc_sq"],
                    vals["rate_sq"],
                    s=weights_sq,
                    c="b",
                    alpha=0.5,
                    label=r"$\gamma (z^2|\alpha, \lambda)$ terms",
                )
                ax.set_xlabel(r"$\alpha$")
                ax.set_ylabel(r"$\lambda$")
                ax.set_xlim(0, 5)
                ax.set_ylim(0, 5)
                ax.grid()
                ax.legend(frameon=False, loc=2)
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
                y = get_z_test().cpu() * cfg.particle0.temperature
                f_learned = vals["f_learned"]

                sign = 1 if cfg.particle0.is_boson else -1
                Phi_learned = torch.log((1 + sign * f_learned) / f_learned)
                energy = (y**2 + (0 * cfg.particle0.mass) ** 2).sqrt()  # x = 0
                energy_rel = energy / cfg.particle0.temperature
                slope, intercept, wrmse = least_squares_linear_fit(energy, Phi_learned)
                Phi_fit = slope * energy + intercept
                temperature = 1 / slope
                chem_potential = intercept * temperature
                if step == "final":
                    LOGGER.info(
                        f"Log fit: T={temperature:.4e}, mu={chem_potential:.4e}, wrmse={wrmse:.4e}"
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
                ax1.plot(energy_rel, Phi_learned.abs(), "r-", label="learned")
                ax1.plot(energy_rel, Phi_fit.abs(), "k--", label="fit")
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
                ax2.plot(energy_rel, diff.abs(), "r-")
                ax2.set_ylabel(r"$|\Phi_\mathrm{NN}-\Phi_\mathrm{fit}|$")
                ax2.set_xlabel(r"$E$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax2.set_yticks(yvals)
                for yval in yvals:
                    ax2.plot(energy_rel, energy_rel * 0 + yval, "k--", lw=0.5)
                ax2.set_ylim(1e-7, 1e1)

                ratio = diff / Phi_learned
                ax3.set_yscale("log")
                ax3.plot(energy_rel, ratio.abs(), "r-")
                ax3.set_ylabel(r"$\frac{|\Phi_\mathrm{NN}-\Phi_\mathrm{fit}|}{|\Phi_\mathrm{NN}|}$")
                ax3.set_xlabel(r"$E/T_0$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax3.set_yticks(yvals)
                for yval in yvals:
                    ax3.plot(energy_rel, energy_rel * 0 + yval, "k--", lw=0.5)
                ax3.set_ylim(1e-7, 1e1)
                fig.savefig(file, format="pdf")
                plt.close()

        filename = f"{plot_path}/phi_check_linear.pdf"
        with PdfPages(filename) as file:
            for step, vals in reversed(plot_dict["val_tracker"].items()):
                z = get_z_test().cpu()
                y = z * cfg.particle0.temperature
                zrange = [0, 10]
                mask = z < zrange[1]
                y = y[mask]
                f_learned = vals["f_learned"][mask]

                sign = 1 if cfg.particle0.is_boson else -1
                Phi_learned = -torch.log(f_learned / (1 + sign * f_learned))
                energy = (y**2 + (1 * cfg.particle0.mass) ** 2).sqrt()  # x = 1
                energy_rel = energy / cfg.particle0.temperature
                slope, intercept, wrmse = least_squares_linear_fit(energy, Phi_learned)
                Phi_fit = slope * energy + intercept
                temperature = 1 / slope
                chem_potential = intercept * temperature
                if step == "final":
                    LOGGER.info(
                        f"Linear fit: T={temperature:.4e}, mu={chem_potential:.4e}, wrmse={wrmse:.4e}"
                    )

                fig, axs = plt.subplots(
                    3,
                    1,
                    figsize=(5, 5),
                    sharex=True,
                    gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.00},
                )
                ax1, ax2, ax3 = axs
                ax1.plot(energy_rel, Phi_learned, "r-", label="learned")
                ax1.plot(energy_rel, Phi_fit, "k--", label="fit")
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
                ax2.plot(energy_rel, diff.abs(), "r-")
                ax2.set_ylabel(r"$|\Phi_\mathrm{NN}-\Phi_\mathrm{fit}|$")
                ax2.set_xlabel(r"$E$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax2.set_yticks(yvals)
                for yval in yvals:
                    ax2.plot(energy_rel, energy_rel * 0 + yval, "k--", lw=0.5)
                ax2.set_ylim(1e-7, 1e1)

                ratio = diff / Phi_learned
                ax3.set_yscale("log")
                ax3.plot(energy_rel, ratio.abs(), "r-")
                ax3.set_ylabel(r"$\frac{|\Phi_\mathrm{NN}-\Phi_\mathrm{fit}|}{|\Phi_\mathrm{NN}|}$")
                ax3.set_xlabel(r"$E/T_0$")
                yvals = [1e0, 1e-2, 1e-4, 1e-6]
                ax3.set_yticks(yvals)
                for yval in yvals:
                    ax3.plot(energy_rel, energy_rel * 0 + yval, "k--", lw=0.5)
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


def get_z_test():
    return 10 ** torch.linspace(-2, 2, 100000)
