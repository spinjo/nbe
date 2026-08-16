#!/bin/bash
# Produces every npz paper/equilibrium.py reads. Run from the repo root:
#   bash paper/equilibrium_runs.sh
# Runs are SEQUENTIAL: page 2's x-axis is training wall-clock, so a shared GPU would corrupt it.
#
# READ THE RATIO COLUMN AS AN ORDER OF MAGNITUDE, NOT A NUMBER. Three runs of this script on the same
# tree on 2026-08-15 -- two under load, one idle -- gave boson/fermion natgrad-vs-Adam ratios of
# 3791x/4854x, 5328x/10992x and 1895x/4926x. The runs themselves are deterministic: med/max |r-1| and
# the per-step MAEs come out byte-identical every time. What moves is how many steps of each
# optimizer fit in the window, and the window is defined in SECONDS (the time 100 natural-gradient
# steps take), so anything that changes the natgrad/Adam speed ratio -- load, clocks, thermals --
# moves the comparison by ~3x. The figure's claim is 3-4 orders of magnitude and every run supports
# it; do not quote a single ratio to two digits. A contended run is still a valid ACCURACY check.
set -e

EXP=paper_equilibrium
rm -rf "runs/$EXP"  # a leftover dir from a crashed attempt aborts run.py
COMMON="--config-name=phi4_1 exp_type=phi4_1 seed=0 evaluate=false exp_name=$EXP
        training.iterations=1500 training.validate_interval=1
        training.es_min_delta=0.0 training.es_patience=100000
        pretrain.gate_strict=false pretrain.gate_retries=0"
# batchsize matched to natural gradient; lr tuned inside the plotted window on both the MAE reached
# and that the curve is still descending at its edge (0.06 goes lower, then bounces back up)
ADAM="training=gd training.optimizer=Adam training.lr=0.02 training.scheduler=null
      training.batchsize=300"

# name is_boson mass logx0 [overrides...]; logx_max == logx_min marches zero steps -> pretrain only
run() {
  local name=$1 is_boson=$2 mass=$3 logx=$4
  shift 4
  venv/bin/python run.py $COMMON run_name="$name" \
    model.is_boson=$is_boson model.mass=$mass \
    evolution.logx_min=$logx evolution.logx_max=$logx "$@"
}

for spec in "boson_m0 true 0.0 -2.0" "boson_m1 true 1.0 0.0" \
            "fermion_m0 false 0.0 -2.0" "fermion_m1 false 1.0 0.0"; do
  set -- $spec
  run "$1" "$2" "$3" "$4"
  cp "runs/$EXP/$1/plots_0/mixture.npz" "paper/equi_$1.mixture.npz"
  cp "runs/$EXP/$1/plots_0/telemetry.npz" "paper/equi_$1.telemetry.npz"
  # only the massless pair gets an Adam counterpart: LOSS_CASES, the two curves page 2 draws
  if [[ "$1" == *_m0 ]]; then
    run "adam_$1" "$2" "$3" "$4" $ADAM
    cp "runs/$EXP/adam_$1/plots_0/telemetry.npz" "paper/equi_$1.adam_telemetry.npz"
  fi
done
rm -rf "runs/$EXP"

venv/bin/python paper/equilibrium.py
