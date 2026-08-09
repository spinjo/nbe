#!/bin/bash
# Produces every npz paper/best_collision.py reads, for both processes. Run from the repo root:
#   bash paper/collision_runs.sh
# ~20 min: ~3 min BEST 2->2, ~9 min BEST 2->3 (8 Vegas integrals per point in 9-D, not 4 in 6-D),
# the rest beans. There is no march (t_max=0), only the pretrain and a t=0 collision sweep, so both
# sides fit on one laptop GPU. 2->2 feeds best_collision.pdf; 2->3 has no figure and appears in
# best_collision.txt alone.
set -e

EXP=paper_collision
EXP3=paper_collision_2to3
rm -rf "runs/$EXP" "runs/$EXP3"  # a leftover dir from a crashed attempt aborts run.py
export BEST_DIR=${BEST_DIR:-../best}

# the reference the figure is measured against, from the official solver cloned next to this repo
[ -d "$BEST_DIR" ] || {
  echo "$BEST_DIR missing: git clone https://github.com/best-hep/best" >&2
  exit 1
}
venv/bin/python paper/best_baseline.py
venv/bin/python paper/best_baseline.py --process 2to3

# evaluation.nsamples only feeds the xdependence walk (batchsize x nsamples phase-space points at
# once, which OOMs a 6 GB GPU); no paper npz depends on it. The npz budgets are nsamples_collision,
# drawn in chunks of collision.nsamples, and those keep their config values.
venv/bin/python run.py --config-name=best_2to2_collision seed=0 \
  exp_name=$EXP run_name=collision \
  evaluation.nsamples=200 evaluation.collision_npz_dir="runs/$EXP/collision/plots_0"

cp runs/$EXP/collision/plots_0/beans_collision_*.npz paper/
rm -rf "runs/$EXP"

# same sweep on the number-changing bath. The npz stem differs (beans_collision_2to3_*), so the two
# file sets share paper/ without overwriting each other; there is no semi-analytical curve here.
venv/bin/python run.py --config-name=best_2to3_collision seed=0 \
  exp_name=$EXP3 run_name=collision \
  evaluation.nsamples=200 evaluation.collision_npz_dir="runs/$EXP3/collision/plots_0"

cp runs/$EXP3/collision/plots_0/beans_collision_2to3_*.npz paper/
rm -rf "runs/$EXP3"

venv/bin/python paper/best_collision.py
