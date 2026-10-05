#!/bin/bash
# The runs behind paper/best_collision.py, for 2<->2 and 2<->3: BEST's own rate (needs the BEST repo
# at $BEST_DIR), then NBE's rate at t = 0 with plain and MadNIS sampling. Run from the repo root:
#   bash paper/collision_runs.sh
set -e

export BEST_DIR=${BEST_DIR:-../best}

mkdir -p paper/best_collision
python paper/best_baseline.py
python paper/best_baseline.py --process 2to3

rm -f paper/best_collision/beans_collision_*.npz

# a CUDA MadNIS run can exit 134 at teardown, after all outputs are written
run_leg() {
  local rc=0
  python run.py "$@" || rc=$?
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

python paper/best_collision.py
