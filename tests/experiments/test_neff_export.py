"""The paper npz contract for the neff march curves."""

import json

import numpy as np

from experiments.neff.export import march_npz_arrays
from experiments.provenance import save_npz

META = {"exp_name": "neff_nomix", "coupling": True, "species": ["nu_e", "nu_x"]}


def test_coupled_march_arrays_and_meta_roundtrip(tmp_path):
    arrays = march_npz_arrays(
        [0.01, 0.1, 1.0, 100.0],
        [1.0, 1.0, 1.2, 1.4],
        META,
        neff=[3.0, 3.0, 3.02, 3.03],
        rho_nu=[[2.0, 4.0], [2.0, 4.0], [2.01, 4.01], [2.02, 4.015]],
        rho_nu0=[2.0, 4.0],
        dofs=[2.0, 4.0],
    )
    path = save_npz(str(tmp_path), "neff_evolution", arrays)
    assert path.endswith("neff_evolution.npz")

    d = np.load(path)
    assert set(d.files) == {"x", "T_EM_over_T0", "neff", "rho_nu", "rho_nu0", "dofs", "meta"}
    assert d["rho_nu"].shape == (4, 2)
    assert np.allclose(d["rho_nu"][0], d["rho_nu0"])  # the x0 anchor is the first row
    meta = json.loads(str(d["meta"]))
    assert meta["exp_name"] == "neff_nomix" and meta["species"] == ["nu_e", "nu_x"]


def test_em_only_key_set():
    """No neutrino at all, so a neff or rho_nu consumer gets a KeyError, not a flat curve."""
    assert "rho_nu" not in march_npz_arrays([0.01, 1.0], [1.0, 1.3], META, neff=[3.0, 3.0])
    assert set(march_npz_arrays([0.01, 1.0], [1.0, 1.3], META)) == {"x", "T_EM_over_T0", "meta"}
