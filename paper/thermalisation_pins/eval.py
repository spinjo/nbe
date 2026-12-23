"""{2to2,2to3}.npz for thermalisation_pins.py: n/n0 and rho/rho0 over t with and without the number
and energy pins, normalised to the fit at t = 0. CPU, seconds.
"""

import numpy as np

RUNS = "runs/reproduce1/thermalisation_"
OUT = "paper/thermalisation_pins"
PINS = ("pin_off", "pin_E", "pin_N", "pin_NE")


def main(process):
    out = {}
    for pin in PINS:
        d = np.load(f"{RUNS}{process}_{pin}/plots_0/telemetry.npz")
        out[f"{pin}/t"] = np.concatenate([[0.0], d["clock"]])
        out[f"{pin}/n"] = np.concatenate([[1.0], d["step/n_over_n0"]])
        out[f"{pin}/e"] = np.concatenate([[1.0], d["step/e_over_e0"]])
    np.savez_compressed(f"{OUT}/{process}.npz", **out)


if __name__ == "__main__":
    main("2to2")
    main("2to3")
