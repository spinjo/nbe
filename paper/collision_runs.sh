#!/bin/bash
# Produces every npz paper/best_collision.py reads, for both processes. Run from the repo root:
#   bash paper/collision_runs.sh
# ~25 min on one laptop GPU: ~5 min BEST 2->2, ~9 min BEST 2->3 (8 Vegas integrals per point in 9-D,
# not 4 in 6-D), the rest beans -- each collision config run TWICE, once sampling plainly and once
# through its own trained MadNIS flow. There is no march anywhere here (t_max=0), only the pretrain
# and a t=0 collision sweep. 2->2 feeds best_collision.pdf; 2->3 has no figure and appears in
# best_collision.txt alone.
set -e

export BEST_DIR=${BEST_DIR:-../best}

# the reference the figure is measured against, from the official solver cloned next to this repo
[ -d "$BEST_DIR" ] || {
  echo "$BEST_DIR missing: git clone https://github.com/best-hep/best" >&2
  exit 1
}
venv/bin/python paper/best_baseline.py
venv/bin/python paper/best_baseline.py --process 2to3

# stale curves from an earlier, differently-budgeted run would survive the copies below (the npz name
# carries the budget, so a changed nsamples_collision list does not overwrite), and best_collision.py
# hard-errors on a mixed set rather than plotting one
rm -f paper/beans_collision_*.npz

# a CUDA madnis run aborts at teardown with 134 (SIGABRT) after every output is on disk; that must not
# take `set -e` down with it. Nothing else may be swallowed.
run_leg() {
  local rc=0
  venv/bin/python run.py "$@" || rc=$?
  [ "$rc" = 0 ] || [ "$rc" = 134 ] || return $rc
}

# The pair of legs per process IS the figure: same seed, same pretrain, same budget, one sampled
# plainly and one through the flow that madnis_pretrain trains at t=0 (it runs before _march's
# t_max gate, so a t_max=0 config trains it too). best_collision.py checks the pair came from the
# same system -- pretrain_rel_l2 to rtol=1e-9 -- and refuses to plot it otherwise.
#   evaluation.nsamples only feeds the xdependence walk (batchsize x nsamples phase-space points at
# once, which OOMs a 6 GB GPU); no paper npz depends on it. The npz budgets are nsamples_collision,
# drawn in chunks of collision.nsamples, and those keep their config values.
MAD="collision.madnis.enabled=true collision.madnis.pretrain.enabled=true
     collision.madnis.training.init_seed=0"

for spec in "paper_collision best_2to2_collision beans_collision" \
            "paper_collision_2to3 best_2to3_collision beans_collision_2to3"; do
  set -- $spec
  exp=$1 config=$2 prefix=$3
  rm -rf "runs/$exp"   # a leftover dir from a crashed attempt aborts run.py

  run_leg --config-name=$config seed=0 exp_name=$exp run_name=plain \
    evaluation.nsamples=200 evaluation.collision_npz_dir="runs/$exp/plain/plots_0"

  # the flow leg. Only the sampler differs, so the analytic* curves it rewrites are identical to the
  # plain leg's; the prefix keeps this leg's files apart and only its MC curve is copied out.
  run_leg --config-name=$config seed=0 exp_name=$exp run_name=madnis $MAD \
    evaluation.nsamples=200 evaluation.collision_npz_dir="runs/$exp/madnis/plots_0" \
    evaluation.collision_npz_prefix=${prefix}_madnis

  cp runs/$exp/plain/plots_0/${prefix}_*.npz paper/
  cp runs/$exp/madnis/plots_0/${prefix}_madnis_n*.npz paper/
  rm -rf "runs/$exp"
done

venv/bin/python paper/best_collision.py
