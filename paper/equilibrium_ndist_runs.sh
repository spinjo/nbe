#!/bin/bash
# The runs behind paper/equilibrium_ndist.py: one fit per case and n_dist. Run from the repo root:
#   bash paper/equilibrium_ndist_runs.sh
set -e

EXP=paper_equilibrium_ndist
rm -rf "runs/$EXP"
# as published: rows from the outer law, forward inner draws (reverse sampling postdates the runs)
COMMON="--config-name=phi4_1 exp_type=phi4_1 evaluate=false exp_name=$EXP seed=0
        collision.reverse_sampling=false
        training.es_min_delta=0.0 training.es_patience=100000 training.validate_interval=10
        pretrain.gate_strict=false pretrain.gate_retries=0"
N_DISTS="3 5 10 50"
ITERS=300

mkdir -p paper/equilibrium_ndist
for spec in "boson_m0 bose 0.0 -2.0" "boson_m1 bose 1.0 0.0" \
            "fermion_m0 fermi 0.0 -2.0" "fermion_m1 fermi 1.0 0.0"; do
  set -- $spec
  for n in $N_DISTS; do
    python run.py $COMMON run_name="$1_n$n" \
      training.iterations=$ITERS model.statistics=$2 model.mass=$3 \
      evolution.logx_min=$4 evolution.logx_max=$4 particle0.generator_kwargs.n_dist=$n
    cp "runs/$EXP/$1_n$n/plots_0/mixture.npz" "paper/equilibrium_ndist/$1.n$n.mixture.npz"
  done
done
rm -rf "runs/$EXP"

python paper/equilibrium_ndist.py
