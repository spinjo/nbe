"""best/'s coupling page: an exactly rescaled family must collapse onto one master curve."""

import json

import numpy as np
import pytest
import torch


@pytest.mark.parametrize(
    ("exp_type", "n_collapse"),
    [("best_2to2", 1), ("best_2to3", 2)],  # 2->2 conserves N, so only T_fit gets a collapse page
)
def test_coupling_page_collapses_an_exactly_rescaled_family(
    exp_type, n_collapse, tmp_path, monkeypatch
):
    """A family obeying f(t; lambda) == f(lambda^2 t; 1) shows no deviation from the reference
    master curve, and only the relaxing meters get a collapse page."""
    import matplotlib
    from omegaconf import OmegaConf

    matplotlib.use("Agg")
    from experiments.best import plots

    lines = []
    monkeypatch.setattr(plots.LOGGER, "info", lines.append)

    lams = [0.5, 1.0, 2.0]
    t = torch.logspace(0, 4, 200)
    # one master curve, sampled per coupling at its own rescaled clock u = lambda^2 t
    curves = [[float(1.0 + torch.log10(ti * lam**2)) for lam in lams] for ti in t]
    cfg = OmegaConf.create(
        {
            "exp_type": exp_type,
            "exp_name": exp_type,
            "run_dir": f"runs/{exp_type}/rho_s0",  # coupling.npz's meta names the run it came from
            "seed": 0,
            "model": {"mass": 1.0, "coupling": 1.0, "log_coupling_width": 1.0},
            "evolution": {"t_max": 2.0e4},
            "training": {"batchsize": 300},
            "collision": {"nsamples": 400, "accumulate_nsamples": 1},
        }
    )
    plots._plot_coupling(
        cfg,
        str(tmp_path),
        dict(
            couplings=lams,
            number_changing=exp_type == "best_2to3",
            march_logx=t.tolist(),
            march_n_lam=curves,
            n_start_lam=[1.0] * 3,
            march_e_lam=curves,
            e_start_lam=[1.0] * 3,
            march_T_lam=curves,
        ),
    )
    assert (tmp_path / "coupling.pdf").stat().st_size > 0
    # the curves are persisted too, so the paper figure never needs the march
    npz = np.load(tmp_path / "coupling.npz")
    assert npz["couplings"].tolist() == lams
    assert npz["n_over_n0"].shape == (len(t), len(lams))
    assert npz["e_over_e0"].shape == (len(t), len(lams))
    assert npz["n0"].tolist() == npz["e0"].tolist() == [1.0] * 3
    assert np.allclose(npz["lam2"], [0.25, 1.0, 4.0])
    assert json.loads(str(npz["meta"]))["exp_type"] == exp_type
    collapse_lines = [ln for ln in lines if ln.startswith("Collapse")]
    assert len(collapse_lines) == n_collapse
    for ln in collapse_lines:
        devs = [float(part.split(":")[1]) for part in ln.split("= ")[1].split()]
        assert max(devs) < 1e-3  # log-grid interpolation of a log curve, not a fit error
