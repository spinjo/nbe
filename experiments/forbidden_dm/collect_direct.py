"""Y at the end of the direct (unconditional) fbe and cbe runs, one run per variant and marker r, collected into one npz
for paper/forbidden_dm.pdf (the NBE_f and NBE_mu,T dots).

Every run goes to x_phys 5000 (below r 1.01 phi1 still annihilates after x 500; the ODE tail left at x 5000 is <= 0.16 %,
impl/forbidden-scalar-kinetic-decoupling/tail_window.out). Each row must be a finished direct run of its variant (r_bounds
null) at its r ending at x 5000. Writes r, Y_fbe, Y_cbe, omega_per_Y, and meta (json: per variant and row the exp_name,
run name, source hash, wall).

CUDA_VISIBLE_DEVICES= venv/bin/python -m experiments.forbidden_dm.collect_direct <runs_root> <out.npz>
"""

import json
import os
import sys

import numpy as np

R = np.round(
    np.arange(0.90, 1.2005, 0.01), 3
)  # DRAKE's Fig. 7 markers (every fifth node of its 0.002 grid)
EXP = "final1"
ARM = "forbidden_scalar_kinetic_decoupling__f1_{}_r{}_s0"  # final1.sh rows (configs forbidden_dm / forbidden_dm_cbe)
VARIANTS = ("fbe", "cbe")
X_END = 5000.0


def _tag(r):
    return f"{r:g}".replace(".", "p")


def _arm(runs_root, variant, r):
    name = ARM.format(variant, _tag(r))
    with np.load(os.path.join(runs_root, EXP, name, "yields.npz"), allow_pickle=True) as d:
        meta = json.loads(str(d["meta"]))
        ok = (
            (meta["exp_name"], meta["run_name"]) == (EXP, name)
            and meta["variant"] == variant
            and meta["r_bounds"] is None
            and d["r"].shape == (1,)
            and abs(float(d["r"][0]) - r) < 1e-12
            and abs(float(d["x_phys"][-1]) / X_END - 1) < 1e-6
        )
        if not ok:
            raise SystemExit(f"{EXP}/{name}: not a direct {variant} run at r {r:g} ending at x {X_END:g}")
        return float(d["Y"][-1, 0]), meta


def main(runs_root, out):
    from experiments.provenance import save_npz

    rows = {v: [_arm(runs_root, v, r) for r in R] for v in VARIANTS}
    metas = [m for v in VARIANTS for _, m in rows[v]]
    for key in ("omega_per_Y", "m_gev"):
        if len({m[key] for m in metas}) != 1:
            raise SystemExit(f"the runs differ in {key}")
    meta = dict(
        m_gev=metas[0]["m_gev"],
        x_end=X_END,
        collect="experiments/forbidden_dm/collect_direct.py",
    )
    for v in VARIANTS:
        ms = [m for _, m in rows[v]]
        meta[v] = dict(
            exp_names=[m["exp_name"] for m in ms],
            run_names=[m["run_name"] for m in ms],
            beans_source_hashes=[m["beans_source_hash"] for m in ms],
            wall_s=[m["wall_s"] for m in ms],
        )
    out_dir, name = out.rsplit("/", 1)
    data = dict(
        r=R,
        omega_per_Y=np.array(metas[0]["omega_per_Y"]),
        meta=json.dumps(meta),
    )
    for v in VARIANTS:
        data[f"Y_{v}"] = np.array([y for y, _ in rows[v]])
    print("wrote", save_npz(out_dir, name.removesuffix(".npz"), data), f"({len(R)} r x {len(VARIANTS)} variants)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
