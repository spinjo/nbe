#!/bin/bash
# Produces every npz paper/equilibrium.py reads. Run from the repo root:
#   bash paper/equilibrium_runs.sh
# Runs are SEQUENTIAL: the console table's ms/it columns are wall-clock, so a shared GPU would
# corrupt them.
#
# Two independent sets:
#   page 1  paper/equi_<case>.mixture.npz -- the converged fit, one long seed-0 run per case
#   page 2  paper/equi_seeds/<case>.s<seed>.[adam_]telemetry.npz -- SEEDS seeds x both optimizers,
#           cut to just past the plotted window (see SEED_ITERS)
#   page 3  paper/equi_seeds_long/<case>.s<seed>.adam_telemetry.npz -- the same Adam arms alone,
#           run out to LONG_ITERS (see the page-3 block at the bottom)
#
# Page 2 compares the optimizers at a FIXED ITERATION COUNT, and the per-step MAEs come out
# byte-identical run to run, so the plotted band reproduces exactly. Only the ms/it columns -- the
# quoted price of a natural-gradient step over an Adam one -- move with load, clocks and thermals;
# read those as an order of magnitude, not a number. (Until 2026-08-17 the window was defined in
# SECONDS instead, which made the ratio itself load-dependent by ~3x across runs; that is gone.)
# A contended run is still a valid ACCURACY check.
set -e

EXP=paper_equilibrium
rm -rf "runs/$EXP"  # a leftover dir from a crashed attempt aborts run.py
COMMON="--config-name=phi4_1 exp_type=phi4_1 evaluate=false exp_name=$EXP
        training.es_min_delta=0.0 training.es_patience=100000
        pretrain.gate_strict=false pretrain.gate_retries=0"
# batchsize matched to natural gradient; lr tuned inside the plotted window on both the MAE reached
# and that the curve is still descending at its edge (0.06 goes lower, then bounces back up)
ADAM="training=gd training.optimizer=Adam training.lr=0.02 training.scheduler=null
      training.batchsize=300"
SEEDS="0 1 2 3 4 5 6 7 8 9"
SEED_ITERS=110  # page 2 stops at ITER_REF=100; with scheduler=null and early stopping off, the
                # trajectory does not depend on the budget, so the seed runs need no more than that
RUN_TIMEOUT=600  # hard backstop per run; a healthy one is ~10s (SEED_ITERS) /
                 # ~105s (LONG_ITERS) / ~60s (1500)

# name seed is_boson mass logx0 iterations [overrides...]
# logx_max == logx_min marches zero steps -> pretrain only
run() {
  local name=$1 seed=$2 is_boson=$3 mass=$4 logx=$5 iters=$6
  shift 6
  timeout $RUN_TIMEOUT venv/bin/python run.py $COMMON run_name="$name" seed=$seed \
    training.validate_interval=$VAL_INTERVAL \
    training.iterations=$iters \
    model.is_boson=$is_boson model.mass=$mass \
    evolution.logx_min=$logx evolution.logx_max=$logx "$@"
}

VAL_INTERVAL=1  # pages 1-2 plot every iteration
# --- page 1: the converged fit, four cases at seed 0 ---
for spec in "boson_m0 true 0.0 -2.0" "boson_m1 true 1.0 0.0" \
            "fermion_m0 false 0.0 -2.0" "fermion_m1 false 1.0 0.0"; do
  set -- $spec
  run "$1" 0 "$2" "$3" "$4" 1500
  cp "runs/$EXP/$1/plots_0/mixture.npz" "paper/equi_$1.mixture.npz"
done

# --- page 2: the seed ensemble, massless pair only (LOSS_CASES) ---
mkdir -p paper/equi_seeds
for spec in "boson_m0 true 0.0 -2.0" "fermion_m0 false 0.0 -2.0"; do
  set -- $spec
  for s in $SEEDS; do
    run "$1_s$s" "$s" "$2" "$3" "$4" $SEED_ITERS
    cp "runs/$EXP/$1_s$s/plots_0/telemetry.npz" "paper/equi_seeds/$1.s$s.telemetry.npz"
    run "adam_$1_s$s" "$s" "$2" "$3" "$4" $SEED_ITERS $ADAM
    cp "runs/$EXP/adam_$1_s$s/plots_0/telemetry.npz" "paper/equi_seeds/$1.s$s.adam_telemetry.npz"
  done
done

# --- page 3: the same Adam arms alone, 100x further out ---
# Same optimizer settings, so each curve continues its page-2 one; only the budget differs. The
# validation is thinned to every 10th iteration (at validate_interval=1 it would cost more than the
# training). The 2 x SEEDS runs are ~30 min on a laptop GPU (~65 s boson / ~105 s fermion each).
LONG_ITERS=10000
VAL_INTERVAL=10
mkdir -p paper/equi_seeds_long
for spec in "boson_m0 true 0.0 -2.0" "fermion_m0 false 0.0 -2.0"; do
  set -- $spec
  for s in $SEEDS; do
    run "long_adam_$1_s$s" "$s" "$2" "$3" "$4" $LONG_ITERS $ADAM
    cp "runs/$EXP/long_adam_$1_s$s/plots_0/telemetry.npz" \
       "paper/equi_seeds_long/$1.s$s.adam_telemetry.npz"
  done
done
rm -rf "runs/$EXP"

venv/bin/python paper/equilibrium.py
