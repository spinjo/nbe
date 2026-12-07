#!/bin/bash
# The runs behind paper/equilibrium.py: four converged fits (page 1), then natural gradient vs
# Adam over 10 seeds (page 2) and a long Adam run over 10 seeds (page 3). Run from the repo root:
#   bash paper/equilibrium_runs.sh
set -e

EXP=paper_equilibrium
rm -rf "runs/$EXP"
# as published: rows from the outer law, forward inner draws (reverse sampling postdates the runs)
COMMON="--config-name=phi4_1 exp_type=phi4_1 evaluate=false exp_name=$EXP
        collision.reverse_sampling=false training.es_min_delta=0.0 training.es_patience=100000
        pretrain.gate_strict=false pretrain.gate_retries=0"
ADAM="training=gd training.optimizer=Adam training.lr=0.03 training.scheduler=CosineAnnealingLR
      training.betas=[0.9,0.99] training.batchsize=300"
SEEDS="0 1 2 3 4 5 6 7 8 9"
SEED_ITERS=110

run() {
  local name=$1 seed=$2 statistics=$3 mass=$4 logx=$5 iters=$6
  shift 6
  python run.py $COMMON run_name="$name" seed=$seed \
    training.validate_interval=$VAL_INTERVAL \
    training.iterations=$iters \
    model.statistics=$statistics model.mass=$mass \
    evolution.logx_min=$logx evolution.logx_max=$logx "$@"
}

VAL_INTERVAL=1
mkdir -p paper/equilibrium
for spec in "boson_m0 bose 0.0 -2.0" "boson_m1 bose 1.0 0.0" \
            "fermion_m0 fermi 0.0 -2.0" "fermion_m1 fermi 1.0 0.0"; do
  set -- $spec
  run "$1" 0 "$2" "$3" "$4" 1500
  cp "runs/$EXP/$1/plots_0/mixture.npz" "paper/equilibrium/$1.mixture.npz"
done

mkdir -p paper/equilibrium/seeds
for spec in "boson_m0 bose 0.0 -2.0" "fermion_m0 fermi 0.0 -2.0"; do
  set -- $spec
  for s in $SEEDS; do
    run "$1_s$s" "$s" "$2" "$3" "$4" $SEED_ITERS
    cp "runs/$EXP/$1_s$s/plots_0/telemetry.npz" "paper/equilibrium/seeds/$1.s$s.telemetry.npz"
    run "adam_$1_s$s" "$s" "$2" "$3" "$4" $SEED_ITERS $ADAM
    cp "runs/$EXP/adam_$1_s$s/plots_0/telemetry.npz" "paper/equilibrium/seeds/$1.s$s.adam_telemetry.npz"
  done
done

LONG_ITERS=10000
VAL_INTERVAL=10
mkdir -p paper/equilibrium/seeds_long
for spec in "boson_m0 bose 0.0 -2.0" "fermion_m0 fermi 0.0 -2.0"; do
  set -- $spec
  for s in $SEEDS; do
    run "long_adam_$1_s$s" "$s" "$2" "$3" "$4" $LONG_ITERS $ADAM
    cp "runs/$EXP/long_adam_$1_s$s/plots_0/telemetry.npz" \
       "paper/equilibrium/seeds_long/$1.s$s.adam_telemetry.npz"
  done
done
rm -rf "runs/$EXP"

python paper/equilibrium.py
