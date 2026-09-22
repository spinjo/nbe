"""Build `paper/neff_evolution.npz` for `paper/neff_evolution.py`'s PAGE 1 out of an ATAO battery.

Page 1 with flavour oscillations cannot be written by the march export alone. `NeffATAOExperiment`
marches the three EIGENSTATES of H_eff, so `runs/<scan>/npz/<arm>.npz` carries
rho_nu in the MASS basis (nu_1, nu_2, nu_3) -- the physics, but not the panel's statement, which is
how much energy each FLAVOUR ends up with. That read-out, F_aa = sum_i |V_ai(x,y)|^2 f_i(x,y)
integrated against y^3, is recorded per committed step by `NeffATAO.atao_diagnostics` as
`step/rho_nu_{e,mu,tau}` in `plots_<idx>/telemetry.npz`. This script is the join: march npz for
x / T_EM / N_eff, telemetry for the flavour curves, both keyed on the same committed steps (checked,
not assumed -- the telemetry clock must equal the march's own x past its x0 row).

The two sources use DIFFERENT quadratures (the march's own vs a trapezoid on the validation grid),
so the flavour curves are normalized on their OWN first row rather than on the march's rho_nu0 --
a 1.7e-5 units mismatch would otherwise land straight on top of the 6.2e-5 nu_mu/nu_tau split. That
first row is the first committed step rather than x0 itself; at that point the neutrinos have taken
1.8e-6 of their eventual 5.8e-3, i.e. 0.03% of the drawn signal, and the value is carried in the
meta as `flavour_anchor_slip` so the figure can print it.

The curves are ONE seed -- the adaptive steppers do not share an x grid, so a seed mean would have
to interpolate -- chosen as the seed whose N_eff is closest to the ensemble mean. The whole ensemble
rides along in `meta["seeds"]`, which is what `paper/neff_evolution.py` prints as the +- on every
number it quotes.

Run:
  venv/bin/python scripts/neff_evolution_drop.py runs/scan42_b --arm D_osc
  venv/bin/python paper/neff_evolution.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from experiments.neff.export import march_npz_arrays
from experiments.provenance import save_npz

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# telemetry key `step/rho_nu_<tag>` (experiments.neff.mixing.FLAVOURS) -> the npz's species name
FLAVOURS = {"e": "nu_e", "mu": "nu_mu", "tau": "nu_tau"}
EIGENSTATES = ("nu_1", "nu_2", "nu_3")
# the two estimators of the same energy: sum_a F_aa == sum_i f_i identically (a trace), so this
# tolerance is purely quadrature -- the trapezoid on the validation grid against the march's own
TRACE_TOL = 1e-4


def _seed(run_dir, name):
    """One arm: the march curves, the flavour read-out, and the meta that identifies the physics."""
    march = np.load(os.path.join(run_dir, "npz", f"{name}.npz"), allow_pickle=True)
    meta = json.loads(str(march["meta"]))
    if meta["exp_type"] != "neff_atao":
        raise SystemExit(f"{name}: exp_type={meta['exp_type']!r}, not an ATAO (mixing) march")
    if meta["march_incomplete"]:
        raise SystemExit(f"{name}: march_incomplete -- the endpoint is not the endpoint")
    if not meta["coupling"]:
        raise SystemExit(f"{name}: coupling is off, so the neutrinos cannot heat")
    if list(meta["species"]) != list(EIGENSTATES):
        raise SystemExit(f"{name}: species {meta['species']} are not the ATAO eigenstates")

    telem = sorted(glob.glob(os.path.join(run_dir, name, "plots_*", "telemetry.npz")))
    if not telem:
        raise SystemExit(f"{name}: no plots_*/telemetry.npz -- the flavour read-out lives there")
    t = np.load(telem[-1], allow_pickle=True)
    missing = [a for a in FLAVOURS if f"step/rho_nu_{a}" not in t.files]
    if missing:
        raise SystemExit(f"{name}: telemetry has no step/rho_nu_{missing[0]} -- pre-ATAO run?")
    # the join: telemetry is recorded once per COMMITTED step, the march npz prepends its x0 row
    x, clock = march["x"], np.asarray(t["clock"], dtype=float)
    if clock.shape != x[1:].shape or np.any(clock != x[1:]):
        raise SystemExit(
            f"{name}: telemetry clock ({clock.size} steps) is not the march's x past x0 "
            f"({x.size - 1}) -- the flavour curves would be drawn against the wrong x"
        )
    flavour = np.stack([np.asarray(t[f"step/rho_nu_{a}"], dtype=float) for a in FLAVOURS], axis=1)
    # x0 row: at x0 the state is the boundary equilibrium in EVERY basis (F = f * 1), so the first
    # committed step stands in for it -- see the module docstring for the 1.8e-6 that costs
    flavour = np.vstack([flavour[:1], flavour])
    mass = march["rho_nu"] / march["rho_nu0"]
    trace = flavour[-1].sum() / flavour[0].sum() - mass[-1].mean()
    if abs(trace) > TRACE_TOL:
        raise SystemExit(
            f"{name}: flavour and eigenstate energies disagree by {trace:+.2e} at the endpoint "
            "-- one of the two read-outs is not the neutrino energy"
        )
    return dict(
        name=name,
        meta=meta,
        arrays={k: march[k] for k in march.files if k != "meta"},
        flavour=flavour,
        anchor_slip=float(t["step/e_over_e0"][0] - 1.0),
        trace_gap=float(trace),
    )


def collect(run_dir, arm):
    runs = sorted(glob.glob(os.path.join(run_dir, f"{arm}_s*"))) or [os.path.join(run_dir, arm)]
    runs = [r for r in runs if os.path.isdir(r)]
    if not runs:
        raise SystemExit(f"no {arm}(_s*) under {run_dir}")
    seeds = [_seed(run_dir, os.path.basename(r)) for r in runs]
    for s in seeds[1:]:  # one physics, many draws: anything else is not one ensemble
        for key in ("qed_order", "processes", "logx_min", "logx_max", "rtol"):
            if key not in s["meta"] or key not in seeds[0]["meta"]:
                raise SystemExit(f"{s['name']}: no {key!r} in the meta -- a pre-2026-09-16 march")
            if s["meta"][key] != seeds[0]["meta"][key]:
                raise SystemExit(
                    f"{s['name']}: {key}={s['meta'][key]!r} but {seeds[0]['name']} has "
                    f"{seeds[0]['meta'][key]!r} -- these arms are not one ensemble"
                )
    return seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="the scan directory, e.g. runs/scan42_b")
    ap.add_argument("--arm", default="D_osc", help="arm prefix; its _s* runs are the ensemble")
    ap.add_argument("--out", default=os.path.join(REPO, "paper", "neff_evolution"))
    ap.add_argument("--name", default="neff_evolution")
    args = ap.parse_args()

    seeds = collect(args.run_dir, args.arm)
    neff = np.array([s["meta"]["neff_final"] for s in seeds])
    ratios = np.array([s["flavour"][-1] / s["flavour"][0] for s in seeds])
    ref = seeds[int(np.argmin(np.abs(neff - neff.mean())))]
    print(f"{len(seeds)} seeds from {args.run_dir}/{args.arm}, reference {ref['name']}:")
    for s, r in zip(seeds, ratios, strict=True):
        cells = "  ".join(
            f"{a}={100 * (v - 1):.4f}%" for a, v in zip(FLAVOURS.values(), r, strict=True)
        )
        print(
            f"  {s['name']:>10}  N_eff {s['meta']['neff_final']:.6f}  {cells}"
            f"   trace {s['trace_gap']:+.1e}"
        )
    if len(seeds) > 1:
        print(f"  N_eff = {neff.mean():.6f} +/- {neff.std(ddof=1):.6f} (seed sd)")

    meta = dict(
        ref["meta"],
        species=list(FLAVOURS.values()),
        basis="flavour",
        eigen_species=list(EIGENSTATES),
        drop_source=f"{args.run_dir}/{args.arm}",
        flavour_anchor_slip=ref["anchor_slip"],
        seeds=[
            dict(
                run_name=s["name"],
                seed=s["meta"]["seed"],
                sha=s["meta"]["beans_git_sha"],
                neff=s["meta"]["neff_final"],
                T_EM=s["meta"]["T_EM_ratio_final"],
                rho_ratio=list(r),
                rho_eigen_ratio=list(s["arrays"]["rho_nu"][-1] / s["arrays"]["rho_nu0"]),
            )
            for s, r in zip(seeds, ratios, strict=True)
        ],
    )
    arrays = march_npz_arrays(
        ref["arrays"]["x"],
        ref["arrays"]["T_EM_over_T0"],
        meta,
        neff=ref["arrays"]["neff"],
        rho_nu=ref["flavour"],
        rho_nu0=ref["flavour"][0],
        dofs=ref["arrays"]["dofs"],
    )
    print(f"wrote {save_npz(args.out, args.name, arrays)}")


if __name__ == "__main__":
    main()
