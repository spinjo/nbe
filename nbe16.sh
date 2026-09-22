#!/bin/bash
#SBATCH --job-name=nbe16
#SBATCH --time=40:00:00
#SBATCH --partition=a30
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=20G
#SBATCH --chdir=/remote/gpu06/spinner/beans
#SBATCH --nice=10000
#SBATCH --array=1-25%8
#
# =====================================================================================================
# nbe16 -- EVERY CLUSTER-SIZED PAPER RESULT, ONE RUN EACH, ON THE FINAL TREE.  25 arms, ~68 a30-h,
# ~9-10 h wall at %8.  One training per result (seed 0), except the FD table row (six seeds) and the
# FD block (F) that measures that row's uncertainty.
#
#   rsync -av --exclude runs --exclude venv --exclude __pycache__ ./ itp:/remote/gpu06/spinner/beans/
#   NBE16_DRYRUN=1 bash nbe16.sh          # laptop, ~1 min: every arm composes, moves only what it names
#   ssh itp 'cd /remote/gpu06/spinner/beans && sbatch nbe16.sh'
#   NBE16_GRADE=1 bash nbe16.sh           # after COLLECT, from logs + npz
#
# WHAT IS NOT HERE, AND WHY
#   * paper/equilibrium.pdf and paper/best_collision.pdf are LAPTOP figures (REPRODUCE.md 3-4):
#     `bash paper/equilibrium_runs.sh` (~40 min; its ms/it columns are laptop wall-clock) and
#     `bash paper/collision_runs.sh` (~25 min; needs the BEST solver at ../best, which the cluster
#     does not have -- nbe_1's arm died on it in 2 s).
#   * the N_eff uncertainty discussion: the solver rows and outer MC (nbe13-15), the experimental-input
#     bands (nbe_5 block X: IO, th12, th13, dm21 at NuFIT 3 sigma), the spectral-step cross-check.
#
# -----------------------------------------------------------------------------------------------------
# ARMS (seed 0 unless named _s<k>; the canary is seed 16)                reference            a30-h
#   1 canary_fstVb_s16  neff_faster, nbe13's canary verbatim               3.043935643 (test2)   0.4
#   paper/neff_bsm.pdf  (REPRODUCE.md 7) -- second, so the least-known arm starts at once
#   2 P_plane_s0        neff_bsm_cond as shipped: min_iters 5, Ns 1000     test1/test2 points      3-6
#   paper/best_evolution.pdf  (REPRODUCE.md 5)
#   3 best_evolution    best_2to3_rho, w = 0.25 (redraws its couplings)    test2 b23rho_s0 = nbe_1  2.4
#   paper/neff_evolution.pdf  (REPRODUCE.md 6; page 1 the spectral march, page 2 + its FD twin)
#   4 D_osc_s0          neff_atao, qed_order 3                             none on today's physics 0.4
#   5 E_osceq_s0        neff_atao_fd, qed_order 3                          none on today's physics 0.4
#   the effects table (tab:neff) and its QED sentence -- nbe_5's recipe: neff_precision with physics
#   removed by override; NULL = all three mixing angles 0 (= no oscillations)
#   6-8 L1_fd, _s1, _s2 NULL, FD (T, mu) ansatz, qed 0, no thermal mass     nbe_5 3.0341390 /       10.2
#                       seeds 0-2 here, 3-5 in block F: a 6-seed row        3.0341464 / 3.0341465
#   9 L1s               NULL, qed 0, no thermal mass                        nbe_5 3.0340733         4.2
#   10 L2               NULL (finite-T QED on)                              nbe_5 3.0433614         4.2
#   11 L3               neff_precision as shipped = the paper's physics     nbe_5 3.0439211         4.2
#   12 q2 / 13 q3 / 14 q3_tm  the QED sentence, cumulative L1s -> L2        nbe_5 3.0443198 /       12.6
#                                                                           3.0433662 / 3.0433313
#   15 B21              neff_bennett2020 as shipped                        nbe_5 3.0438965         4.3
#   (F) THE FD ROW'S UNCERTAINTY -- is its ~1e-5 seed sd real, and what limits it?
#   16-18 L1_fd_s3..s5  the table recipe, three more seeds -> the row is a 6-seed mean           10.2
#   no-mixing leg (neff_precision_nomix, FD, qed 0, tm off = nbe_5's L1_fd_nomix_s0..s2, reused as
#   the full-budget reference; sd 13.1e-6, 1.75 h each):
#   19-21 Fbud_s0..s2   batchsize 1000 x nsamples 1000 (1/20 of the MC budget)                   ~1.7
#   22 Frtl_s0          rtol x 4 looser (6.25e-6): the FD march's own step error                 ~1
#   23 Frtt_s0          rtol x 4 tighter (3.9e-7; steps x 4^(1/3))                                ~2.8
#   24-25 Fnopin_s0,s1  pins OFF: (T, mu) set by the Gauss-Newton least-squares fit of the full   3.5
#                       kinetic equation instead of by matching n and rho
#
# WHAT TO EXPECT.  Since nbe_5 (source 01adff06) the tree changed only the CONDITIONAL march (control
# points redrawn every iterate), the BSM prior/Picard/batch, and paper/ scripts.  test2's canary read
# +0.0e-6 on the redraw tree, so the nbe_5 arms (6-15) should reproduce nbe_5 to the cross-host
# floor: |d| <= 5e-6, <= 1e-5 for the FD row (it scatters; nbe_3 saw 3.2e-6 on the canary alone).
# More than that is a defect, not noise: diff source.zip against nbe_5's.  D_osc/E_osceq have no
# reference on today's physics (nbe_1/nbe_2 predate the 09-15/16 changes) and are read by eye.
#   WHY THE FD SEED SD IS ~1e-5 (laptop probe 2026-09-22, 5 steps at x = 1..1.16, 3-4 seeds each):
#   with pins on, the Gauss-Newton step of a 2-parameter species is projected to zero and the two
#   pins (n, rho) fix (T, mu) -- an FD march IS the moment-ODE integration of the literature, with MC
#   rates.  Its only noise is the MC estimate of the transfer rates, and that falls as 1/sqrt(budget):
#   the window's nu_e energy gain 6.52e-5 scattered 4.6 % at batchsize 300 x nsamples 128, half
#   that at 4x either.  Scaled to a full march that is ~1e-4..3e-4 at the laptop budget (the size
#   seen in early runs) and ~1e-5 at this budget, 400x larger.  The literature's "1e-3..1e-4" for
#   the FD ansatz is its SYSTEMATIC error (deterministic codes; rate approximations and the ansatz),
#   which no seed ensemble shows.  Block F tests all three claims: sd vs budget (Fbud, expect ~4.5x
#   nbe_5's 13e-6 and NO mean shift), step error (Frtl/Frtt), and whether the answer depends on
#   HOW the ansatz is fitted (Fnopin; the probe window agreed to 3e-7 of 6.5e-5).
#   What the ansatz CANNOT do -- represent the distorted spectrum -- is a bias, not scatter: it shows
#   in the spectral step (L1s - FD, beans -7e-5 raw vs literature -1.2..-2e-4) and in the in-run
#   closure meters (EM-solve drift, Q_fitted - Q), which in nbe_5 tracked N_eff seed by seed.  The
#   grade prints both meters per seed, the row as the 6-seed mean the paper quotes, and the spectral
#   step with its seed error; it warns if the row's displayed 3.03414 flips at the 3.034145 edge.
#   best_evolution redraws its coupling rows now; test2's b23rho_s0 already matched nbe_1 to 3-4e-5.
#   P_plane_s0 is the FIRST plane at min_iters 5 / Ns 1000 -- 6x fewer control-point draws per step
#   than test2's P15 (5 x 1000 vs 15 x 2000), and neither knob was tested alone.  Its checks are free:
#   the gap to the five point anchors test1/test2 already hold (those points ran neff_bsm's OLD
#   15 / 2000; at m 10, 15 -> 30 moved a point by 4e-5) (bar |gap| <= 1.5e-3, the quoted
#   amortization systematic; test2's P15 read +1.05e-3 / -4.1e-4 at m 10.2) and its distance to
#   test2's P15 planes (seed-pair rms 4.5e-4 is the scale).  FALLBACK if it fails the bar: regrid
#   runs/test2/P15_s1 instead (same code and prior; the drop replays its own min_iters/batchsize;
#   rsync its states/ first).  Wall: test2 fits ~2.1 h + ~0.49 h per iterate at Ns 2000, so ~4.5 h
#   at min_iters 5, ~3.4 h after x 1/1.34 for Ns 1000; 3-6 h depending on the plateau exit.
#
# COST (a30-h, from nbe_5/nbe_1/nbe_2/test2 walls): canary 0.4 + plane ~4 (3-6) + best 2.4
#   + D/E 0.8 + L1_fd x 3 10.2 + L1s/L2/L3 12.6 + q2/q3/q3_tm 12.6 + B21 4.3
#   + block F (L1_fd_s3..s5 10.2, Fbud 1.7, Frtl 1.1, Frtt 2.8, Fnopin 3.5) 19.3  =  ~68 (66-70);
#   ~9-10 h wall at %8 (the longest arms are the 4.2-4.3 h neff_precision rungs).
#
# COLLECT (never rsync over the local paper/):
#   rsync -av itp:/remote/gpu06/spinner/beans/runs/nbe16/{npz,*/out_0.log,*/config.yaml,*/config_0.yaml,
#     */source.zip,*/plots_0,P_plane_s0/states} runs/nbe16/
#   NBE16_GRADE=1 bash nbe16.sh
# INSTALL into paper/ once the grade is clean (each figure script redraws from its own folder):
#   cp runs/nbe16/best_evolution/plots_0/coupling.npz paper/best_evolution/best_evolution.npz
#   venv/bin/python paper/best_evolution.py
#   venv/bin/python scripts/neff_evolution_drop.py runs/nbe16 --arm D_osc
#   venv/bin/python scripts/neff_spectra_drop.py runs/nbe16 --spectral D_osc --ansatz E_osceq
#   venv/bin/python paper/neff_evolution.py
#   git rm -q paper/neff_bsm/*.npz          # the old 10-seed no-mixing drop and its 1-D chords
#   venv/bin/python scripts/neff_bsm_paper_drop.py runs/nbe16 --plane P_plane_s0 --num-masses 201 --num-r 101
#   venv/bin/python paper/neff_bsm.py
#   the table and QED sentence are printed by the grade (section 2).
#
# TREE.  Do not touch /remote/gpu06/spinner/beans until the last arm ends; provenance from source.zip.
# =====================================================================================================

set -e
set -f
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=venv/bin/python
EXP=nbe16

NPZ="evaluation.march_npz_dir=runs/$EXP/npz"   # neff configs only: BEST has no march npz keys
NOEVAL="evaluate=false"
Q="model.background.qed_order"
NOTM="model.background.thermal_mass=false"
M="model.mixing"
NULL="$M.sin2_th12=0 $M.sin2_th13=0 $M.sin2_th23=0"
NOPIN="training.pin_number=false training.pin_energy=false"
FD="model.neutrino_fd=true training.pin_tol=1.0e-8"   # = neff_atao_fd, as nbe_5 ran it

# nbe13's canary, verbatim from nbe15.sh / test1.sh / test2.sh -- do not retune it
CANARY="evolution.error_norm.rtol=2.5e-5 training.batchsize=500 evolution.dlogx_max=0.025 evolution.logx_min=-4.605 model.background.thermal_mass=false model.background.qed_order=4"
CANARY_REF=3.043935643

# paper/best_evolution.pdf's recipe (REPRODUCE.md 5)
W025="model.log_coupling_width=0.25 evolution.dlogx=14.1 evolution.dlogx_min=2.8"

#          name | seed | config | need_gb | overrides
SETTINGS=(
  "canary_fstVb_s16 | 16 | neff_faster          | 16 | $CANARY"
  "P_plane_s0       |  0 | neff_bsm_cond        | 16 |"
  "best_evolution   |  0 | best_2to3_rho        |  8 | $W025"
  "D_osc_s0         |  0 | neff_atao            | 16 | $Q=3"
  "E_osceq_s0       |  0 | neff_atao_fd         | 16 | $Q=3"
  "L1_fd            |  0 | neff_precision       | 16 | $NOEVAL $NULL $FD $Q=0 $NOTM"
  "L1_fd_s1         |  1 | neff_precision       | 16 | $NOEVAL $NULL $FD $Q=0 $NOTM"
  "L1_fd_s2         |  2 | neff_precision       | 16 | $NOEVAL $NULL $FD $Q=0 $NOTM"
  "L1s              |  0 | neff_precision       | 16 | $NOEVAL $NULL $Q=0 $NOTM"
  "L2               |  0 | neff_precision       | 16 | $NOEVAL $NULL"
  "L3               |  0 | neff_precision       | 16 | $NOEVAL"
  "q2               |  0 | neff_precision       | 16 | $NOEVAL $NULL $Q=2 $NOTM"
  "q3               |  0 | neff_precision       | 16 | $NOEVAL $NULL $Q=3 $NOTM"
  "q3_tm            |  0 | neff_precision       | 16 | $NOEVAL $NULL $Q=3"
  "B21              |  0 | neff_bennett2020     | 16 | $NOEVAL"
  "L1_fd_s3         |  3 | neff_precision       | 16 | $NOEVAL $NULL $FD $Q=0 $NOTM"
  "L1_fd_s4         |  4 | neff_precision       | 16 | $NOEVAL $NULL $FD $Q=0 $NOTM"
  "L1_fd_s5         |  5 | neff_precision       | 16 | $NOEVAL $NULL $FD $Q=0 $NOTM"
  "Fbud_s0          |  0 | neff_precision_nomix |  8 | $NOEVAL $FD $Q=0 $NOTM training.batchsize=1000 collision.nsamples=1000"
  "Fbud_s1          |  1 | neff_precision_nomix |  8 | $NOEVAL $FD $Q=0 $NOTM training.batchsize=1000 collision.nsamples=1000"
  "Fbud_s2          |  2 | neff_precision_nomix |  8 | $NOEVAL $FD $Q=0 $NOTM training.batchsize=1000 collision.nsamples=1000"
  "Frtl_s0          |  0 | neff_precision_nomix |  8 | $NOEVAL $FD $Q=0 $NOTM evolution.error_norm.rtol=6.25e-6"
  "Frtt_s0          |  0 | neff_precision_nomix |  8 | $NOEVAL $FD $Q=0 $NOTM evolution.error_norm.rtol=3.9e-7"
  "Fnopin_s0        |  0 | neff_precision_nomix |  8 | $NOEVAL $FD $Q=0 $NOTM $NOPIN"
  "Fnopin_s1        |  1 | neff_precision_nomix |  8 | $NOEVAL $FD $Q=0 $NOTM $NOPIN"
)

n=${#SETTINGS[@]}

# --- compose-only mode ---------------------------------------------------------------------------
if [[ -n "${NBE16_DRYRUN:-}" ]]; then
  # the #SBATCH header is a literal, so an arm past the array's upper bound would never be submitted
  declared=$(sed -n 's/^#SBATCH --array=1-\([0-9]*\).*/\1/p' "$0")
  if [[ -n "$declared" && "$declared" != "$n" ]]; then
    echo "FAIL #SBATCH --array=1-$declared but the table has $n arms -- fix the header" >&2; exit 1
  fi
  NBE16_ROWS="$(printf '%s\n' "${SETTINGS[@]}")" NBE16_NPZ="$NPZ" NBE16_EXP="$EXP" \
  $PY - <<'PYEOF'
import os
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import ListConfig, OmegaConf

BOOKKEEPING = {"exp_name", "seed", "run_name", "jobid", "evaluation.march_npz_dir",
               "evaluation.march_npz_name"}
LITERAL = {"true": True, "false": False, "null": None}
PLOTTED = {"best_evolution", "D_osc_s0", "E_osceq_s0", "P_plane_s0"}  # their figure data is a plot product


def flatten(node, prefix=""):
    out = {}
    if isinstance(node, dict):
        for k, v in node.items():
            out |= flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(node, list):
        out[prefix] = str(node)
    else:
        out[prefix] = node
    return out


def matches(literal, got):
    """Does the composed value match the override's literal? Never raises on a bad literal."""
    if literal in LITERAL:
        return got is LITERAL[literal] or got == LITERAL[literal]
    if isinstance(got, ListConfig):
        return literal.replace(" ", "") == str(OmegaConf.to_object(got)).replace(" ", "")
    if isinstance(got, bool) or got is None:
        return False
    if isinstance(got, (int, float)):
        try:
            return abs(float(literal) - float(got)) <= 1e-12 * max(1.0, abs(float(got)))
        except ValueError:
            return False
    return literal == got


exp = os.environ["NBE16_EXP"]
npz = os.environ["NBE16_NPZ"].split()
rows = [r for r in os.environ["NBE16_ROWS"].splitlines() if r.strip()]
bad, names, bare = [], set(), {}

with initialize_config_dir(config_dir=str(Path("config").resolve()), version_base=None):
    for row in rows:
        name, seed, cfg_name, need_gb, ov = [t.strip() for t in row.split("|", 4)]
        if name in names:
            bad.append(f"{name}: duplicate run_name")
        names.add(name)
        if Path("runs", exp, name).exists():
            bad.append(f"{name}: runs/{exp}/{name} already exists")
        if cfg_name not in bare:
            bare[cfg_name] = flatten(OmegaConf.to_container(compose(config_name=cfg_name)))
        claimed = {}
        for tok in ov.split():
            if "=" not in tok or tok.startswith(("~", "+")):
                bad.append(f"{name}: override token {tok!r} is not a plain key=value")
                continue
            k, v = tok.split("=", 1)
            claimed[k] = v
        book = [f"exp_name={exp}", f"seed={seed}", f"run_name={name}", "jobid=1"]
        if cfg_name.startswith("neff"):
            book += npz + [f"evaluation.march_npz_name={name}"]
        try:
            cfg = compose(config_name=cfg_name, overrides=ov.split() + book)
        except Exception as exc:  # an unknown key must fail here, not hours into an A30 job
            bad.append(f"{name}: does not compose -- {type(exc).__name__}: {exc}")
            continue
        for k, literal in claimed.items():
            got = OmegaConf.select(cfg, k)
            if not matches(literal, got):
                bad.append(f"{name}: {k} composed to {got!r}, override said {literal}")
        flat = flatten(OmegaConf.to_container(cfg))
        stray = {k for k, v in flat.items() if bare[cfg_name].get(k, "??") != v}
        stray -= set(claimed) | BOOKKEEPING
        if stray:
            bad.append(f"{name}: moved {sorted(stray)} without being asked to")
        if name in PLOTTED and not cfg.plot:
            bad.append(f"{name}: plot is off, so its figure data would not be written")
        extra = f"qed_order={OmegaConf.select(cfg, 'model.background.qed_order')}"
        if name == "P_plane_s0":
            b = cfg.model.bsm
            lo, hi = float(b.m_phi) * 10.0 ** -float(b.log_mass_width), float(b.m_phi) * 10.0 ** float(b.log_mass_width)
            if abs(lo - 1.0) > 1e-5 or abs(hi - 20.0) > 1e-4 or list(b.r_bounds) != [2.01, 2.7]:
                bad.append(f"{name}: prior m_phi [{lo:.6g}, {hi:.6g}], r {list(b.r_bounds)}")
            if cfg.picard.min_iters != 5 or cfg.training.batchsize != 1000:
                bad.append(f"{name}: min_iters {cfg.picard.min_iters} / Ns {cfg.training.batchsize}, "
                           "expected neff_bsm_cond's 5 / 1000")
            if cfg.picard.fixed_iters is None and cfg.picard.min_iters < 1:
                bad.append(f"{name}: conditional march with no exit guard (the stepper refuses it)")
            if (int(cfg.evaluation.num_masses), int(cfg.evaluation.num_r)) != (39, 25):
                bad.append(f"{name}: eval grid is not test2's 39 x 25, the anchors would miss nodes")
            extra = (f"m_phi [{lo:.4g}, {hi:.4g}] r {list(b.r_bounds)} min_iters={cfg.picard.min_iters} "
                     f"Ns={cfg.training.batchsize}")
        elif name == "best_evolution":
            if not float(cfg.model.log_coupling_width) > 0 or cfg.picard.min_iters < 1:
                bad.append(f"{name}: not a redrawing coupling-conditional march")
            extra = f"w={cfg.model.log_coupling_width} min_iters={cfg.picard.min_iters}"
        elif cfg_name.startswith("neff"):
            m = cfg.model.mixing if "mixing" in cfg.model else None
            angles = "none" if m is None else f"{m.sin2_th12:g}/{m.sin2_th13:g}/{m.sin2_th23:g}"
            extra += (f" tm={cfg.model.background.thermal_mass} fd={cfg.model.neutrino_fd} "
                      f"angles={angles} Ns={cfg.training.batchsize}")
        print(f"ok   {len(names):2d}  {name:16s} seed={seed:<3s} {cfg_name:17s} {extra}")

print(f"\n--- {len(rows)} arms, {len(bad)} problems ---")
for b_ in bad:
    print("FAIL", b_)
sys.exit(1 if bad else 0)
PYEOF
  exit $?
fi

# --- grading -------------------------------------------------------------------------------------
if [[ -n "${NBE16_GRADE:-}" ]]; then
  NBE16_ROWS="$(printf '%s\n' "${SETTINGS[@]}")" NBE16_EXP="$EXP" CANARY_REF="$CANARY_REF" \
  $PY - <<'PYEOF'
import hashlib
import json
import os
import re
import sys

import numpy as np
from scipy.interpolate import CubicSpline

exp = os.environ["NBE16_EXP"]
ref = float(os.environ["CANARY_REF"])
rows = [r.split("|")[0].strip() for r in os.environ["NBE16_ROWS"].splitlines() if r.strip()]
WALL = re.compile(r"Finished experiment .* after ([0-9.]+)min")
FLOOR = re.compile(r"FLOOR-COMMIT")
# nbe_5 (source 01adff06, 2026-09-17), seed 0 raw values: the references arms 5-12 must reproduce
NBE5 = {"L1_fd": 3.0341390, "L1_fd_s1": 3.0341464, "L1_fd_s2": 3.0341465, "L1s": 3.0340733, "L2": 3.0433614, "L3": 3.0439211,
        "q2": 3.0443198, "q3": 3.0433662, "q3_tm": 3.0433313, "B21": 3.0438965}
FD = ("L1_fd", "L1_fd_s1", "L1_fd_s2", "L1_fd_s3", "L1_fd_s4", "L1_fd_s5")
BAR = dict.fromkeys(FD, 1e-5)  # FD rows scatter; everything else 5e-6
CLOSURE = re.compile(r"Q_fitted-Q \(final\)=(\S+); EM-solve drift \(final, signed\)=(\S+)")


def neff_of(name):
    f = f"runs/{exp}/npz/{name}.npz"
    if not os.path.exists(f):
        return None
    return json.loads(str(np.load(f, allow_pickle=True)["meta"]))["neff_final"]


print(f"{'arm':18s} {'wall/h':>6s} {'steps':>5s} {'floor':>5s} {'source.zip':>10s}  N_eff")
sources = set()
for name in rows:
    log = f"runs/{exp}/{name}/out_0.log"
    if not os.path.exists(log):
        print(f"{name:18s} -- no log")
        continue
    text = open(log).read()
    w = WALL.findall(text)
    wall = f"{float(w[-1]) / 60:6.2f}" if w else "  RUN?"
    steps = len(re.findall(r"\] (?:logx|t)=\S+ ", text))
    v = None if name == "P_plane_s0" else neff_of(name)  # a plane's neff_final is no observable
    z = f"runs/{exp}/{name}/source.zip"
    md5 = hashlib.md5(open(z, "rb").read()).hexdigest()[:8] if os.path.exists(z) else "--"
    sources.add(md5)
    print(f"{name:18s} {wall} {steps:5d} {len(FLOOR.findall(text)):5d} {md5:>10s}  "
          f"{'' if v is None else f'{v:.7f}'}")
if len(sources - {"--"}) > 1:
    print(f"!! {len(sources - {'--'})} different source trees -- the arms are not one tree")

# 0. THE TREE CHECK
can = neff_of("canary_fstVb_s16")
if can is None:
    print("\nCANARY: no value -- read the rest at your own risk")
else:
    dc = (can - ref) * 1e6
    verdict = "OK" if abs(dc) < 15 else "MOVED -- stop and find out why before reading anything else"
    print(f"\nCANARY  N_eff = {can:.9f}  vs test2 {ref:.9f}  ->  {dc:+.1f}e-6   {verdict}")

# 1. REPRODUCTION against nbe_5
print("\n1. THE UNCONDITIONAL ARMS AGAINST nbe_5 (same recipe, seed 0)")
got = {k: neff_of(k) for k in {**NBE5, **dict.fromkeys(FD)}}
for k, r in NBE5.items():
    v = got[k]
    if v is None:
        print(f"   {k:6s} pending")
        continue
    bar = BAR.get(k, 5e-6)
    ok = "ok" if abs(v - r) <= bar else f"MOVED (bar {bar:.0e})"
    print(f"   {k:6s} {v:.7f}  nbe_5 {r:.7f}  {1e6 * (v - r):+6.1f}e-6  {ok}")

# 2. THE PAPER NUMBERS: table, QED sentence, B21 -- rounded as the paper prints them
print("\n2. tab:neff (beans to 5 decimals; deltas are differences of the DISPLAYED values)")
fd = [got[k] for k in FD if got[k] is not None]
got["FD"] = float(np.mean(fd)) if fd else None  # the row the paper quotes: the 6-seed mean
disp = {k: (None if v is None else round(v, 5)) for k, v in got.items()}
ladder = [(f"+ nu-e+- interactions (FD, no QED; mean of {len(fd)})", "FD", None),
          ("+ spectral distortions", "L1s", "FD"),
          ("+ finite-temperature QED (O(e^5) + thermal mass)", "L2", "L1s"),
          ("+ flavour oscillations (NuFIT 6.1)", "L3", "L2")]
for label, a, b in ladder:
    if disp[a] is None or (b and disp[b] is None):
        print(f"   {label:52s} pending")
        continue
    step = "" if b is None else f"{disp[a] - disp[b]:+.5f}"
    print(f"   {label:52s} {disp[a]:.5f}  {step:8s} [{got[a]:.7f}]")
if disp["FD"] is not None and disp["FD"] != 3.03414:
    print(f"   !! the FD row displays {disp['FD']:.5f}, nbe_5's displayed 3.03414: it sits on a rounding"
          " edge, so the spectral step moves by 1e-5 -- quote it with care")

print("\n   THE FD ROW, seed by seed: N_eff against the in-run closure meters (the ansatz misfit")
print("   shows up as EM-energy bookkeeping drift; nbe_5 saw N_eff track it)")
print(f"   {'arm':10s} {'N_eff':>10s} {'Q_fit-Q':>10s} {'EM drift':>10s}  {'L1s - arm':>10s}")
for k in FD:
    log = f"runs/{exp}/{k}/out_0.log"
    c = CLOSURE.findall(open(log).read()) if os.path.exists(log) else []
    q, dr = (float(c[-1][0]), float(c[-1][1])) if c else (float("nan"), float("nan"))
    step = "" if got[k] is None or got["L1s"] is None else f"{1e6 * (got['L1s'] - got[k]):+8.1f}e-6"
    print(f"   {k:10s} {'pending' if got[k] is None else f'{got[k]:.7f}':>10s} {q:+10.2e} {dr:+10.2e}"
          f"  {step:>10s}")
if len(fd) > 1:
    sd = float(np.std(fd, ddof=1))
    print(f"   seed sd {1e6 * sd:.1f}e-6 (nbe_5 4.3e-6); mean {got['FD']:.7f} "
          f"(nbe_5 3.0341440, {1e6 * (got['FD'] - 3.0341440):+.1f}e-6)")
    if got["L1s"] is not None:
        print(f"   spectral step L1s - FD mean = {1e6 * (got['L1s'] - got['FD']):+.1f}e-6 "
              f"+- {1e6 * sd / np.sqrt(len(fd)):.1f}e-6 (seed error of the mean; nbe_5 -70.6)")
print("   QED sentence, cumulative (1e-6, unrounded):")
for label, a, b in [("O(e^2)", "q2", "L1s"), ("O(e^3)", "q3", "q2"),
                    ("electron thermal mass (at O(e^3))", "q3_tm", "q3"),
                    ("O(e^4)+O(e^5)", "L2", "q3_tm"), ("total (= table QED step)", "L2", "L1s")]:
    if got[a] is None or got[b] is None:
        print(f"     {label:36s} pending")
    else:
        print(f"     {label:36s} {1e6 * (got[a] - got[b]):+9.1f}"
              f"   nbe_5 {1e6 * (NBE5[a] - NBE5[b]):+9.1f}")
if got["B21"] is not None:
    print(f"   B21 inputs: {got['B21']:.5f} [{got['B21']:.7f}]  vs B21 2012.02726 Table 4 3.0440 [3.04398]")

# 2b. BLOCK F: what limits the FD row
print("\n2b. BLOCK F (no-mixing leg, FD, qed 0): nbe_5's L1_fd_nomix_s0..s2 are the full-budget reference")


def nomix(k):
    for e in (exp, "nbe_5"):
        f = f"runs/{e}/npz/{k}.npz"
        if os.path.exists(f):
            return json.loads(str(np.load(f, allow_pickle=True)["meta"]))["neff_final"]
    return None


def block(label, arms):
    v = [nomix(a) for a in arms]
    v = [x for x in v if x is not None]
    if not v:
        print(f"   {label:44s} pending")
        return None
    sd = f"sd {1e6 * np.std(v, ddof=1):5.1f}e-6" if len(v) > 1 else " " * 13
    print(f"   {label:44s} {np.mean(v):.7f}  {sd}  n={len(v)}  {[round(x, 7) for x in v]}")
    return float(np.mean(v))


ref = block("reference: Ns 4000 x nsamples 5000 (nbe_5)", [f"L1_fd_nomix_s{i}" for i in range(3)])
bud = block("Fbud: Ns 1000 x nsamples 1000 (1/20 budget)", [f"Fbud_s{i}" for i in range(3)])
rtl = block("Frtl: rtol x 4 looser, seed 0", ["Frtl_s0"])
rtt = block("Frtt: rtol x 4 tighter, seed 0", ["Frtt_s0"])
nop = block("Fnopin: pins off (least-squares fit), s0/s1", ["Fnopin_s0", "Fnopin_s1"])
s0 = nomix("L1_fd_nomix_s0")
if ref is not None:
    for lab, v, base in (("budget: Fbud - ref (MC bias; expect 0 within sd)", bud, ref),
                         ("step: Frtl - ref s0", rtl, s0), ("step: Frtt - ref s0", rtt, s0),
                         ("fit: Fnopin - ref (seeds 0,1 vs 0..2)", nop, ref)):
        if v is not None and base is not None:
            print(f"   {lab:52s} {1e6 * (v - base):+7.1f}e-6")
print("   Expect Fbud sd ~4.5x the reference's (1/sqrt of a 20x budget) and no mean shift beyond it;")
print("   a mean shift is an O(1/N) MC bias, a step shift beyond ~sd is the FD row's step error, and")
print("   Fnopin moving by more than the sd is a real dependence on how the ansatz is fitted.")

# 3. neff_evolution arms (informational: the figure scripts print the rest)
print("\n3. paper/neff_evolution arms")
for k in ("D_osc_s0", "E_osceq_s0"):
    v = neff_of(k)
    spec = f"runs/{exp}/{k}/plots_0/endpoint_spectra.npz"
    print(f"   {k:10s} {'pending' if v is None else f'{v:.6f}'}"
          f"   endpoint_spectra {'present' if os.path.exists(spec) else 'MISSING (page 2 needs it)'}")
print("   no reference on today's physics; the shipped 5-seed scan42 means were 3.043926 / 3.043890")

# 4. BEST
print("\n4. paper/best_evolution")
sys.path.insert(0, "paper")
path = f"runs/{exp}/best_evolution/plots_0/coupling.npz"
try:
    import best_evolution as bev
except Exception as exc:
    bev = None
    print(f"   (paper/best_evolution.py not importable: {exc})")
if bev is not None:
    for label, p in (("shipped paper/best_evolution (nbe_1)", "paper/best_evolution/best_evolution.npz"),
                     ("nbe16 best_evolution", path)):
        print(f"\n   {label}")
        if os.path.exists(p):
            data = bev.load(p)
            bev.check_consistency(data)
            bev.summarize(data)
        else:
            print(f"   (missing: {p})")
    print("   test2's redraw arm matched the shipped one to 3-4e-5 in n/n0 and <= 8e-5 in collapse.")


# 5. THE PLANE against the point anchors test1/test2 already hold
def plane(path):
    d = np.load(path, allow_pickle=True)
    return d["m_phi"], d["r_by_point"], d["neff_by_mass"]


print("\n5. P_plane_s0 (min_iters 5, Ns 1000): amortization gap to the existing per-point runs")
pp = f"runs/{exp}/npz/P_plane_s0.npz"
if not os.path.exists(pp):
    print("   pending")
else:
    gm, gr, gn = plane(pp)
    ref15 = [f"runs/test2/npz/P15_s{s}.npz" for s in (1, 2)]
    ref15 = [plane(p) for p in ref15 if os.path.exists(p)]
    print(f"   {'anchor':22s} {'point':>10s} {'plane':>10s} {'gap':>10s}  {'test2 P15 gap':>13s}")
    # test2's points sit ON nodes of this grid (same prior, 39 x 25)
    for tag, m, r in (("m10.19 r2.355 (test2)", 10.192911367803914, 2.355),
                      ("m10.19 r2.01  (test2)", 10.192911367803914, 2.01)):
        f = f"runs/test2/npz/pt_m10p2{'' if r == 2.355 else 'r2p01'}_s1.npz"
        if not os.path.exists(f):
            print(f"   {tag:22s} (missing {f})")
            continue
        pt = float(np.load(f)["neff"][-1])
        j = int(np.hypot((gm - m) / m, (gr - r) / r).argmin())
        g15 = np.mean([n[j] for _, _, n in ref15]) - pt if ref15 else float("nan")
        print(f"   {tag:22s} {pt:10.6f} {gn[j]:10.6f} {gn[j] - pt:+10.2e}  {g15:+13.2e}")
    # test1's points: 3 seeds each at r 2.355, read off the r 2.355 row by a spline in log m
    row = np.abs(gr - 2.355) < 1e-9
    o = np.argsort(gm[row])
    spl = CubicSpline(np.log(gm[row][o]), gn[row][o])
    for tag in ("m1p67", "m5p48", "m18p0"):
        fs = [f"runs/test1/npz/pt_{tag}_s{s}.npz" for s in (1, 2, 3)]
        fs = [f for f in fs if os.path.exists(f)]
        if not fs:
            print(f"   {tag:22s} (missing runs/test1/npz/pt_{tag}_s*)")
            continue
        pts = [np.load(f, allow_pickle=True) for f in fs]
        m = float(json.loads(str(pts[0]["meta"]))["bsm_m_phi"])
        pt = float(np.mean([float(p["neff"][-1]) for p in pts]))
        v = float(spl(np.log(m)))
        print(f"   {tag + ' r2.355 (test1)':22s} {pt:10.6f} {v:10.6f} {v - pt:+10.2e}")
    print("   bar: |gap| <= 1.5e-3, the quoted amortization systematic")
    if ref15:
        mean15 = np.mean([n for _, _, n in ref15], axis=0)
        d = gn - mean15
        print(f"   vs test2 P15 mean (min_iters 15, Ns 2000): rms {np.sqrt(np.mean(d ** 2)):.2e}, "
              f"mean {d.mean():+.2e}, max|d| {np.abs(d).max():.2e}   (P15 seed-pair rms 4.5e-4)")
PYEOF
  exit $?
fi

# --- the array job -------------------------------------------------------------------------------
if (( SLURM_ARRAY_TASK_ID < 1 || SLURM_ARRAY_TASK_ID > n )); then
  echo "unknown SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID (have $n arms)" >&2; exit 1
fi

# an ENOSPC export is unrecoverable mid-march, and the plane writes ~95 MB of states
avail=$(df -Pk . | awk 'NR==2 {print $4}')
if (( avail < 15 * 1024 * 1024 )); then
  echo "FATAL: $((avail / 1024)) MB free on $(pwd) -- refusing to march into an ENOSPC export" >&2
  exit 1
fi

IFS='|' read -r run_name seed config need_gb overrides <<< "${SETTINGS[$((SLURM_ARRAY_TASK_ID - 1))]}"
run_name=$(echo "$run_name" | xargs); seed=$(echo "$seed" | xargs)
config=$(echo "$config" | xargs);    need_gb=$(echo "$need_gb" | xargs)

if [[ -e "runs/$EXP/$run_name" ]]; then
  echo "FATAL: runs/$EXP/$run_name already exists -- refusing to overwrite a finished arm." >&2
  exit 1
fi

# Resource check, NOT a provenance gate.
have_gb=$($PY -c "import torch;print(int(torch.cuda.get_device_properties(0).total_memory//2**30))" 2>/dev/null || echo 0)
if (( have_gb > 0 && have_gb < need_gb )); then
  echo "FATAL: $run_name is declared for a >= ${need_gb} GB device; this one has ${have_gb} GB." >&2
  exit 1
fi

extra=""
if [[ $config == neff* ]]; then extra="$NPZ evaluation.march_npz_name=$run_name"; fi
echo "=== $run_name (seed $seed, config $config, ${have_gb} GB GPU): $overrides"
$PY run.py --config-name="$config" \
  exp_name="$EXP" seed="$seed" run_name="$run_name" jobid="${SLURM_JOB_ID:-null}" \
  $extra $overrides
