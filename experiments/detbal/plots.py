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
    from matplotlib.backends.backend_pdf import PdfPages

    val_step = plot_dict["val_step"]
    with PdfPages(f"{plot_path}/training.pdf") as file:
        plot_training_metric(
            file=file,
            metrics=[plot_dict["train_loss"], plot_dict["val_loss"]],
            metric_label="Loss",
            labels=["train", "val"],
            xs=[None, val_step],
            lr=plot_dict["train_lr"],
            logy=True,
        )
        train, val = plot_dict["train_metrics"], plot_dict["val_metrics"]
        for key in train:
            for curve, label, x in ((train[key], "train", None), (val[key], "val", val_step)):
                if curve:
                    plot_training_metric(
                        file=file,
                        metrics=[curve],
                        metric_label=key,
                        labels=[label],
                        xs=[x],
                        logy=key in _LOGY_METRICS,
                    )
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
