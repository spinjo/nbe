"""neff_evolution/neff_evolution.npz for neff_evolution.py's page 1, from one finished neff run.

The march npz (runs/<exp>/npz/<run>.npz) carries x and T_EM; the flavour energies rho_nu come from
the run's telemetry (step/rho_nu_{e,mu,tau}, one row per committed step) and are normalised on the
first one.
"""

import argparse
import json
import os

import numpy as np

OUT = "paper/neff_evolution/neff_evolution.npz"
FLAVOURS = {"e": "nu_e", "mu": "nu_mu", "tau": "nu_tau"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir", help="e.g. runs/neff_table")
    ap.add_argument("run", help="run_name inside exp_dir")
    args = ap.parse_args()

    march = np.load(os.path.join(args.exp_dir, "npz", f"{args.run}.npz"))
    tel = np.load(os.path.join(args.exp_dir, args.run, "plots_0", "telemetry.npz"))
    rho = np.stack([tel[f"step/rho_nu_{a}"] for a in FLAVOURS], axis=1)
    rho = np.vstack([rho[:1], rho])  # the march npz leads with its x0 row

    meta = dict(json.loads(str(march["meta"])), species=list(FLAVOURS.values()))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(
        OUT,
        x=march["x"],
        T_EM_over_T0=march["T_EM_over_T0"],
        rho_nu=rho,
        rho_nu0=rho[0],
        meta=json.dumps(meta),
    )


if __name__ == "__main__":
    main()
