"""{quantum,boltzmann,test_momenta}.npz for bimodal.py: phi1's f(y) at the figure's x of the two
marches, each continued by its _late run, and the test momenta by origin from
experiments/bimodal/diagnostics.py (<quantum run>_diag.npz). CPU, seconds.
"""

import json

import numpy as np

RUNS = "runs/reproduce1"
OUT = "paper/bimodal"
X = (13.0, 220.0, 1.4e4)


def spectra(name):
    parts = [np.load(f"{RUNS}/bimodal_{name}{part}/yields.npz") for part in ("", "_late")]
    x = np.concatenate([d["snap_x"] for d in parts])
    f = np.concatenate([d["snap_f"] for d in parts])
    rows = [int(np.argmin(np.abs(np.log(x / v)))) for v in X]
    np.savez_compressed(f"{OUT}/{name}.npz", x=x[rows], y=parts[0]["snap_y"], f=f[rows])


def test_momenta():
    d = np.load(f"{RUNS}/bimodal_quantum_diag.npz")
    out = dict(lny_edges=d["lny_edges"])
    for i, snap in enumerate(json.loads(str(d["meta"]))["snapshots"]):
        channels = snap["channels"]
        out[f"rows_{i}"] = d[f"{snap['tag']}_rows"][: 1 + len(channels)]  # f, then the channels
        out[f"channels_{i}"] = np.array(channels)
    np.savez_compressed(f"{OUT}/test_momenta.npz", **out)


if __name__ == "__main__":
    spectra("quantum")
    spectra("boltzmann")
    test_momenta()
