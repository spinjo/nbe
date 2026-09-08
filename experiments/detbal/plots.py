"""Detailed-balance plots: the clock is the training iteration, not x. Setpoints come from
eval_utils.setpoint_vals, so every page builder is a shared one."""

from experiments.distribution_plots import F_LABELS, P_LABELS, plot_setpoints
from experiments.plots import plot_training_metric

_Y2F_LABELS = (
    r"$y^2 f(y)$",
    r"$|(y^2 f)_\mathrm{NN} - (y^2 f)_\mathrm{equi}|$",
    r"$|(y^2 f)_\mathrm{NN}/(y^2 f)_\mathrm{equi}-1|$",
)

_LOGY_METRICS = {
    "absdev_eta_density",
    "absdev_energy_density",
    "absdev_pressure_density",
    "absdev_number_density",
    "collision_std",
    "sigma_min",  # natgrad singular values
    "sigma_max",
}


def train_plotter(cfg, plot_path, plot_dict):
    _plot_training(plot_path, plot_dict)
    plot_setpoints(
        plot_path,
        plot_dict["setpoints"],
        # p(y) and y^2 f are O(1); f(y) spans decades
        [
            ("distribution", "f", F_LABELS, False),
            ("density", "prob", P_LABELS, True),
            ("y2f", "y2f", _Y2F_LABELS, True),
        ],
        clock_name="iteration",
        phi_fit=True,
        mixture=True,
    )


def _plot_training(plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(f"{plot_path}/training.pdf") as file:
        plot_training_metric(
            file=file,
            metrics=[plot_dict["train_loss"], plot_dict["val_loss"]],
            metric_label="Loss",
            labels=["train", "val"],
            xs=[None, plot_dict["val_step"]],
            rightmetric=plot_dict["train_lr"],
            rightlabel="Learning rate",
            logy=True,  # loss >= 0
        )
        if plot_dict["grad_norm"]:
            plot_training_metric(
                file=file,
                metrics=[plot_dict["grad_norm"]],
                metric_label="Gradient norm",
                logy=True,
            )
        train_metrics, val_metrics = plot_dict["train_metrics"], plot_dict["val_metrics"]
        keys = list(train_metrics) + [
            k for k in val_metrics if k != "step" and k not in train_metrics
        ]
        for key in keys:
            metrics, labels, xs = [], [], []
            if train_metrics.get(key):
                metrics.append(train_metrics[key])
                labels.append("train")
                xs.append(None)
            if val_metrics.get(key):
                metrics.append(val_metrics[key])
                labels.append("val")
                xs.append(plot_dict["val_step"])
            if not metrics:
                continue
            plot_training_metric(
                file=file,
                metrics=metrics,
                metric_label=key,
                labels=labels,
                xs=xs,
                logy=key in _LOGY_METRICS,
            )
