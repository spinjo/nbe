"""Detailed-balance plots, clocked by training iteration."""

from experiments.plots import F_LABELS, P_LABELS, plot_setpoints, plot_training_metric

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
    "sigma_min",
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
            lr=plot_dict["train_lr"],
            logy=True,
        )
        train_metrics, val_metrics = plot_dict["train_metrics"], plot_dict["val_metrics"]
        for key in train_metrics:
            curves = [
                (curve, label, x)
                for curve, label, x in (
                    (train_metrics[key], "train", None),
                    (val_metrics[key], "val", plot_dict["val_step"]),
                )
                if curve
            ]
            if not curves:
                continue
            metrics, labels, xs = map(list, zip(*curves, strict=True))
            plot_training_metric(
                file=file,
                metrics=metrics,
                metric_label=key,
                labels=labels,
                xs=xs,
                logy=key in _LOGY_METRICS,
            )
