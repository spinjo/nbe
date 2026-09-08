#!/bin/bash
# Produces every npz paper/best_collision.py reads, for both processes. Run from the repo root:
#   bash paper/collision_runs.sh
set -e

export BEST_DIR=${BEST_DIR:-../best}

[ -d "$BEST_DIR" ] || {
  echo "$BEST_DIR missing: git clone https://github.com/best-hep/best" >&2
  exit 1
}
venv/bin/python paper/best_baseline.py
venv/bin/python paper/best_baseline.py --process 2to3

# a stale differently-budgeted npz would survive the copies below
rm -f paper/best_collision/beans_collision_*.npz

# a CUDA madnis run exits 134 at teardown after all outputs are written
run_leg() {
  local rc=0
  venv/bin/python run.py "$@" || rc=$?
  [ "$rc" = 0 ] || [ "$rc" = 134 ] || return $rc
}

MAD="collision.madnis.enabled=true collision.madnis.pretrain.enabled=true
     collision.madnis.training.init_seed=0"

for spec in "paper_collision best_2to2_collision beans_collision" \
            "paper_collision_2to3 best_2to3_collision beans_collision_2to3"; do
  set -- $spec
  exp=$1 config=$2 prefix=$3
  rm -rf "runs/$exp"

  run_leg --config-name=$config seed=0 exp_name=$exp run_name=plain \
    evaluation.nsamples=200 evaluation.collision_npz_dir="runs/$exp/plain/plots_0"

  run_leg --config-name=$config seed=0 exp_name=$exp run_name=madnis $MAD \
    evaluation.nsamples=200 evaluation.collision_npz_dir="runs/$exp/madnis/plots_0" \
    evaluation.collision_npz_prefix=${prefix}_madnis

  cp runs/$exp/plain/plots_0/${prefix}_*.npz paper/best_collision/
  cp runs/$exp/madnis/plots_0/${prefix}_madnis_n*.npz paper/best_collision/
  rm -rf "runs/$exp"
done

venv/bin/python paper/best_collision.py
