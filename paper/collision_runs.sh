#!/bin/bash
# Produces every npz paper/best_collision.py reads, for both processes. Run from the repo root:
#   bash paper/collision_runs.sh
# ~35 min: ~5 min BEST 2->2, ~9 min BEST 2->3 (8 Vegas integrals per point in 9-D, not 4 in 6-D),
# the rest beans -- plain sampling from the collision configs, then the same budget through a trained
# MadNIS flow from the driver. There is no march anywhere here (t_max=0, and the driver stubs it
# out), only the pretrain and a t=0 collision sweep, so every leg fits on one laptop GPU. 2->2 feeds
# best_collision.pdf; 2->3 has no figure and appears in best_collision.txt alone.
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

# The NBE+MadNIS series: the same 1e6 budget drawn through the TRAINED flow. The collision configs
# above cannot produce it -- their t_max=0 returns from _march before madnis_pretrain, so their flow
# would stay at identity and reproduce the plain curve exactly. The driver runs the same production
# path with the march stubbed out (DF pretrain, build_stepper, madnis_pretrain) and then calls the
# same _eval_collision + npz writer on the pretrained flow, so only the sampler differs. Its own
# analytic* copies stay in the scratch dir; only the MC curve belongs in paper/. Both legs want the
# GPU to themselves: on a 6 GB card the flow pretrain OOMs (madspace's own allocator, not torch's)
# when another job still holds memory -- rerun the leg rather than reading anything into the failure.
MADDIR=$(mktemp -d)
venv/bin/python scripts/madnis_sigma_driver.py --config-name best_2to2 --arm gd --seed 0 \
  --paper-nsamples 1000000 --paper-dir "$MADDIR" --override \
  evaluation.collision_npz_prefix=beans_collision_madnis \
  collision.nsamples=500 collision.madnis.training.init_seed=0

# the 2->3 budgets are TOTALS over its two processes (collision.nsamples is split across them), so
# both numbers are twice the 2->2 leg's to draw the same 1e6 per process in the same 500-sized chunks
venv/bin/python scripts/madnis_sigma_driver.py --config-name best_2to3 --arm gd --seed 0 \
  --paper-nsamples 2000000 --paper-dir "$MADDIR" --override \
  evaluation.collision_npz_prefix=beans_collision_2to3_madnis \
  collision.nsamples=1000 collision.madnis.training.init_seed=0

cp "$MADDIR"/beans_collision_madnis_n1000000.npz "$MADDIR"/beans_collision_2to3_madnis_n2000000.npz paper/
rm -rf "$MADDIR"

venv/bin/python paper/best_collision.py
