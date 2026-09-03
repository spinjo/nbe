"""The paper npz contract for the neff march curves: key sets per run type, shapes and meta.
Pure round-trip on synthetic curves -- no experiment is constructed, per the standing
no-heavy-e2e preference."""

import json

import numpy as np
import pytest

from experiments.neff.export import march_npz_arrays, write_march_npz

META = {"exp_name": "neff_nomix", "coupling": True, "species": ["nu_e", "nu_x"]}


def _run_c(n=4):
    """A coupled march: no entropy reference (invalid with the coupling on), two species."""
    return march_npz_arrays(
        [0.01, 0.1, 1.0, 100.0][:n],
        [1.0, 1.0, 1.2, 1.4][:n],
        META,
        neff=[3.0, 3.0, 3.02, 3.03][:n],
        rho_nu=[[2.0, 4.0], [2.0, 4.0], [2.01, 4.01], [2.02, 4.015]][:n],
        rho_nu0=[2.0, 4.0],
        dofs=[2.0, 4.0],
    )


def test_run_c_arrays_and_meta_roundtrip(tmp_path):
    arrays = _run_c()
    path = write_march_npz(str(tmp_path), "neff_evolution", arrays)
    assert path.endswith("neff_evolution.npz")

    d = np.load(path)
    assert set(d.files) == {"x", "T_EM_over_T0", "neff", "rho_nu", "rho_nu0", "dofs", "meta"}
    assert "T_ref_over_T0" not in d.files  # the reference is only valid with the coupling off
    assert d["rho_nu"].shape == (4, 2)
    # the x0 anchor is the recorded first row, so a per-species ratio starts at exactly 1
    assert np.allclose(d["rho_nu"][0], d["rho_nu0"])

    meta = json.loads(str(d["meta"]))
    assert meta["exp_name"] == "neff_nomix" and meta["species"] == ["nu_e", "nu_x"]
    assert meta["n_steps"] == 4


def test_uncoupled_and_em_only_key_sets():
    """Run B carries the entropy reference; Run A (em_only) has no neutrino at all, so no
    neff/rho_nu -- a consumer gets a KeyError, not a silently flat curve."""
    run_b = march_npz_arrays(
        [0.01, 1.0], [1.0, 1.3], META, T_ref_over_T0=[1.0, 1.3], neff=[3.0, 3.0]
    )
    assert "T_ref_over_T0" in run_b and "rho_nu" not in run_b

    run_a = march_npz_arrays([0.01, 1.0], [1.0, 1.3], META, T_ref_over_T0=[1.0, 1.3])
    assert set(run_a) == {"x", "T_EM_over_T0", "T_ref_over_T0", "meta"}


def test_length_and_shape_mismatches_raise():
    """A curve out of step with x would draw against the wrong abscissa: fail at write time."""
    with pytest.raises(ValueError, match="neff"):
        march_npz_arrays([0.01, 1.0], [1.0, 1.3], META, neff=[3.0])
    with pytest.raises(ValueError, match="rho_nu"):
        march_npz_arrays(
            [0.01, 1.0],
            [1.0, 1.3],
            META,
            rho_nu=[[2.0], [2.0]],
            rho_nu0=[2.0, 4.0],
            dofs=[2.0, 4.0],
        )
