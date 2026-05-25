import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages

from experiments.plots import plot_training_metric


def plotter(cfg, plot_path, plot_dict):
    if cfg.train:
        filename = f"{plot_path}/training.pdf"
        with PdfPages(filename) as file:
            plot_training_metric(
                file=file,
                metrics=[plot_dict["train_loss"], plot_dict["val_loss"]],
                metric_label="Loss",
                labels=["train", "val"],
                rightmetric=plot_dict["train_lr"],
                rightlabel="Learning rate",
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
            )
            for key in plot_dict["train_metrics"].keys():
                plot_training_metric(
                    file=file,
                    metrics=[plot_dict["train_metrics"][key], plot_dict["val_metrics"][key]],
                    metric_label=key,
                    labels=["train", "val"],
                    logy=key
                    in [
                        "loss_nll",
                        "loss_boundary_mse",
                        "Delta_abs",
                        "std",
                        "t_sq",
                        "n_y1sampling-wins_min",
                        "n_y1sampling-wins_max",
                    ],
                )

    if cfg.evaluate and cfg.evaluation.fixed_x:
        filename = f"{plot_path}/distribution.pdf"
        with PdfPages(filename) as file:
            for key, vals_all in plot_dict["fixed_x"].items():
                for ip, vals in vals_all.items():
                    z, f_learned, f_true = vals["z"], vals["f_learned"], vals["f_true"]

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
                    ax1.set_yscale("log")
                    ax1.legend(frameon=False, loc=3)
                    ax1.text(
                        0.95,
                        0.95,
                        f"{key}, particle {ip}",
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
                    ax3.set_xlim(z.min(), z.max())

                    ax3.set_xlabel(r"$z = y/T_0$")
                    fig.savefig(file, format="pdf")
                    plt.close()

        filename = f"{plot_path}/density.pdf"
        with PdfPages(filename) as file:
            for key, vals_all in plot_dict["fixed_x"].items():
                for ip, vals in vals_all.items():
                    z, prob_learned, prob_true = vals["z"], vals["prob_learned"], vals["prob_true"]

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
                        f"{key}, particle {ip}",
                        transform=ax1.transAxes,
                        ha="right",
                        va="top",
                    )
                    ax1.set_ylim(0, ax1.get_ylim()[1])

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
                    ax3.set_xlim(z.min(), z.max())

                    ax3.set_xlabel(r"$z = y/T_0$")
                    fig.savefig(file, format="pdf")
                    plt.close()

        filename = f"{plot_path}/phi_fit.pdf"
        with PdfPages(filename) as file:
            for key, vals_all in plot_dict["fixed_x"].items():
                for ip, vals in vals_all.items():
                    energy_rel = vals["fit"]["energy_rel"]
                    Phi_fit = vals["fit"]["Phi_fit"]
                    Phi_learned = vals["fit"]["Phi_learned"]
                    temperature = vals["fit"]["temperature"]
                    chem_potential = vals["fit"]["chem_potential"]
                    wrmse = vals["fit"]["wrmse"]
                    temperature0 = vals["fit"]["temperature0"]
                    energy_rel -= vals["m_over_T"]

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
                        f"{key}, particle {ip}"
                        "\n"
                        rf"$T_0$ = {temperature0:>10.4e}",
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
                    yvals = [1e0, 1e-2, 1e-4, 1e-6]
                    ax2.set_yticks(yvals)
                    for yval in yvals:
                        ax2.plot(energy_rel, energy_rel * 0 + yval, "k--", lw=0.5)
                    ax2.set_ylim(1e-7, 1e1)

                    ratio = diff / Phi_learned
                    ax3.set_yscale("log")
                    ax3.plot(energy_rel, ratio.abs(), "r-")
                    ax3.set_ylabel(
                        r"$\frac{|\Phi_\mathrm{NN}-\Phi_\mathrm{fit}|}{|\Phi_\mathrm{NN}|}$"
                    )
                    ax3.set_xlabel(r"$(E-m)/T_0$")
                    yvals = [1e0, 1e-2, 1e-4, 1e-6]
                    ax3.set_yticks(yvals)
                    for yval in yvals:
                        ax3.plot(energy_rel, energy_rel * 0 + yval, "k--", lw=0.5)
                    ax3.set_ylim(1e-7, 1e1)
                    ax3.set_xlim(energy_rel.min(), energy_rel.max())

                    fig.savefig(file, format="pdf")
                    plt.close()

    if cfg.evaluate and cfg.evaluation.xdependence:
        filename = f"{plot_path}/xdependence.pdf"
        with PdfPages(filename) as file:
            xvals = plot_dict["x_many"]
            vals = plot_dict["xdependence"]
            x = vals["x"][0]
            bins = np.geomspace(cfg.evaluation.xrange[0], cfg.evaluation.xrange[1], 50)
            counts, edges = np.histogram(xvals, bins=bins)
            log_widths = np.diff(np.log(edges))
            heights = counts / (counts.sum() * log_widths)

            def plot_func(y, ax, label=None):
                if len(y.shape) == 1:
                    ax.plot(x, y, label=label)
                else:
                    lower, mid, upper = torch.quantile(
                        y, torch.tensor([0.1, 0.5, 0.9]).cpu(), dim=0
                    )
                    ax.plot(x, mid, label=label)
                    color = ax.lines[-1].get_color()
                    ax.plot(x, lower, "r-", alpha=0.3, color=color)
                    ax.plot(x, upper, "r-", alpha=0.3, color=color)
                    ax.fill_between(x, lower, upper, alpha=0.2, color=color)

            for key, val in vals.items():
                if key in ("x", "contributions", "contributions_diff"):
                    continue

                fig, ax = plt.subplots()
                ax.set_xscale("log")
                if key not in [
                    "Delta",
                    "C",
                    "C/H",
                    "fluid_LHS",
                    "fluid_RHS",
                    "C/Gamma_pls",
                    "C/Gamma_mns",
                    "df_dlogx",
                    "chem_potential",
                ]:
                    ax.set_yscale("log")

                axr = ax.twinx()
                axr.bar(
                    edges[:-1], heights, width=np.diff(edges), align="edge", alpha=0.2, color="r"
                )

                if key in ["C/H abs", "Gamma_pls/H", "Gamma_mns/H", "Delta_abs"]:
                    ax.plot(x, x * 0 + 1, "k--")

                if isinstance(val, dict):
                    for ip in range(len(val)):
                        plot_func(val[ip], ax, f"particle {ip}")
                else:
                    plot_func(val, ax)
                ax.set_xlabel(r"$x$")
                ax.set_ylabel(key)
                ax.set_xlim(cfg.evaluation.xrange[:2])
                ax.legend(frameon=False, loc=1)
                fig.savefig(file, format="pdf", bbox_inches="tight")
                plt.close()

            for ip in range(len(vals["contributions"])):
                fig, ax = plt.subplots()
                ax.set_xscale("log")
                ax.set_yscale("log")

                axr = ax.twinx()
                axr.bar(
                    edges[:-1], heights, width=np.diff(edges), align="edge", alpha=0.2, color="r"
                )

                for label, y in vals["contributions"][ip].items():
                    plot_func(y.abs(), ax, label)
                ax.set_xlabel(r"$x$")
                ax.set_ylabel(f"C contributions from particle {ip}")
                ax.set_xlim(cfg.evaluation.xrange[:2])
                ax.legend(frameon=False, loc=1)
                fig.savefig(file, format="pdf", bbox_inches="tight")
                plt.close()

            for ip in range(len(vals["contributions_diff"])):
                fig, ax = plt.subplots()
                ax.set_xscale("log")
                ax.set_yscale("log")

                axr = ax.twinx()
                axr.bar(
                    edges[:-1], heights, width=np.diff(edges), align="edge", alpha=0.2, color="r"
                )

                for label, y in vals["contributions_diff"][ip].items():
                    plot_func(y.abs(), ax, label)
                ax.set_xlabel(r"$x$")
                ax.set_ylabel(f"C contributions from particle {ip}")
                ax.set_xlim(cfg.evaluation.xrange[:2])
                ax.legend(frameon=False, loc=1)
                fig.savefig(file, format="pdf", bbox_inches="tight")
                plt.close()


def get_z_test(m_over_T, zmin=1e-5, zmax=10):
    zmax = (2 * zmax * m_over_T + zmax**2) ** 0.5
    return torch.linspace(zmin, zmax, 10000)
