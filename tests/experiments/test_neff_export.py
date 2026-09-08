"""The paper npz contract for the neff march curves: key sets per run type, shapes and meta."""

import json

import numpy as np
import pytest

from experiments.neff.export import march_npz_arrays
from experiments.npz import save_npz

META = {"exp_name": "neff_nomix", "coupling": True, "species": ["nu_e", "nu_x"]}


def _coupled(n=4):
    """Synthetic curves for a coupled two-species march."""
    return march_npz_arrays(
        [0.01, 0.1, 1.0, 100.0][:n],
        [1.0, 1.0, 1.2, 1.4][:n],
        META,
        neff=[3.0, 3.0, 3.02, 3.03][:n],
        rho_nu=[[2.0, 4.0], [2.0, 4.0], [2.01, 4.01], [2.02, 4.015]][:n],
        rho_nu0=[2.0, 4.0],
        dofs=[2.0, 4.0],
    )


def test_coupled_march_arrays_and_meta_roundtrip(tmp_path):
    """A coupled march round-trips its curves and its meta."""
    arrays = _coupled()
    path = save_npz(str(tmp_path), "neff_evolution", arrays)
    assert path.endswith("neff_evolution.npz")

    d = np.load(path)
    assert set(d.files) == {"x", "T_EM_over_T0", "neff", "rho_nu", "rho_nu0", "dofs", "meta"}
    assert d["rho_nu"].shape == (4, 2)
    # the x0 anchor is the recorded first row, so a per-species ratio starts at exactly 1
    assert np.allclose(d["rho_nu"][0], d["rho_nu0"])

    meta = json.loads(str(d["meta"]))
    assert meta["exp_name"] == "neff_nomix" and meta["species"] == ["nu_e", "nu_x"]


def test_em_only_key_set():
    """An em_only run has no neutrino at all, so a consumer of neff or rho_nu gets a KeyError
    rather than a silently flat curve."""
    assert "rho_nu" not in march_npz_arrays([0.01, 1.0], [1.0, 1.3], META, neff=[3.0, 3.0])
    assert set(march_npz_arrays([0.01, 1.0], [1.0, 1.3], META)) == {"x", "T_EM_over_T0", "meta"}


def test_extra_arrays_bypass_the_step_length_check():
    """A conditional march's endpoint curves live on the control-point axis, not the step axis."""
    arrays = march_npz_arrays(
        [0.01, 1.0], [1.0, 1.3], META, extra={"m_phi": [1.0, 2.0, 3.0], "neff_by_mass": [3.0] * 3}
    )
    assert len(arrays["m_phi"]) == 3 and len(arrays["x"]) == 2


def test_length_mismatch_raises():
    """A curve out of step with x fails at write time, not by drawing against a wrong abscissa."""
    with pytest.raises(ValueError, match="neff"):
        march_npz_arrays([0.01, 1.0], [1.0, 1.3], META, neff=[3.0])
    with pytest.raises(ValueError, match="rho_nu"):
        march_npz_arrays(
            [0.01, 1.0], [1.0, 1.3], META, rho_nu=[[2.0, 4.0]], rho_nu0=[2.0, 4.0], dofs=[2.0, 4.0]
        )


def test_rho_nu_without_its_anchor_raises():
    """rho_nu is only readable alongside rho_nu0 and dofs, so the triple is all-or-nothing."""
    with pytest.raises(ValueError, match="rho_nu needs"):
        march_npz_arrays([0.01, 1.0], [1.0, 1.3], META, rho_nu=[[2.0], [2.0]])
