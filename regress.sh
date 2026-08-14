#!/bin/bash

# regress -- the standing REGRESSION SUITE.  Not a scan: it asks no scientific question.  It exists so
# that the aggressive cleanup pass (removing try/except guards, warnings and unused options) can be
# done with a mechanical "did anything move?" check instead of by inspection.
#
# HOW IT IS USED.  RUN THE FILE, do not sbatch it -- it claims the next free runs/regress_NNN and
# submits itself with that tag.  Twice, on the SAME a30 partition, before and after each batch:
#
#     ./regress.sh                                  # -> runs/regress_001, on the pre-cleanup tree
#     ...clean up...
#     ./regress.sh                                  # -> runs/regress_002
#     venv/bin/python scripts/regress_collect.py --tag 002 --baseline 001
#
# Every output of every arm lands under runs/regress_NNN/ and nowhere else; see OUTPUT CONTAINMENT.
#
# YOU DO NOT ALWAYS WANT ALL 62.  The tiers are contiguous in the array, and extra arguments pass
# straight through to sbatch:
#
#     ./regress.sh --array=33-56          # tiers D+E: the option matrix alone, ~0.9 GPU-h
#     ./regress.sh --array=16-62          # everything except tier A, ~4.7 GPU-h
#     ./regress.sh                        # all of it, ~10.5 GPU-h
#
# OUTPUT CONTAINMENT.  Nothing outside runs/regress_NNN/ is ever written.  Two configs make this a
# live risk rather than a truism -- best_2to2_collision and best_2to3_collision ship
# `collision_npz_dir: paper`, whose own comment reads "overwritten on every run" -- so the $CNPZ
# override that redirects them is enforced twice: the dry run audits every task's RESOLVED config for
# an npz dir outside runs/, and each array task re-checks its own before launching and refuses if it
# would escape.  Neither check trusts the task rows to have kept the override.
#
# The cheap tiers are the right per-batch loop and tier A the right per-milestone one: tier A is 15 of
# the 62 arms but 5.0 of the 9.7 GPU-h, while tiers B-G together are 47 arms in 4.7 h.  Ranges:
#     A 1-15   B 16-18   C 19-32   D 33-53   E 54-56   F 57-61   G 62
#
# The collector prints one row per arm and flags anything that moved beyond the seed band.  A dry run
# that composes every task's hydra config WITHOUT launching anything (catches an override of an
# undeclared key -- the silent-hole failure mode that voided four scan23 arms) is:
#
#     REGRESS_DRYRUN=1 bash regress.sh
#
# Run that after every cleanup batch that touches config/: it costs ~3 min on a laptop and is the
# cheapest half of the suite's value.  It also audits output paths, so it fails on a task row that
# would write outside runs/.
#
# BUDGET.  62 tasks, ~10.5 GPU-hours of EXPECTED work.  MEASURED on the a30s by tag 001 (2026-08-14):
# 58 finishing arms took 8.9 GPU-h, and the three that were still capped too low there (B_nB x2 at 50,
# C_iia2d at 35) add ~1.5 h at the caps they now carry.  The task COUNT is high and the cost is not: 21 of
# the 62 are tier-D p41 arms at ~1 min each -- a third of the rows for 6% of the wall.  p41 being a
# 1-minute carrier is exactly why it is cheap to be exhaustive about the option matrix there, and why
# trimming that tier would buy nothing but fewer rows to read.
#   Every task is `timeout`-wrapped at the cap in its own row, so one runaway arm cannot eat the
# budget; a timed-out arm is reported as TIMEOUT, not as a silent short result.  The caps sum to
# ~29 GPU-h, which is the hard ceiling -- only reachable if essentially every arm hangs, i.e. if the
# tree is broken far past what this suite is for.  Longest single task (b22, whose 3 seeds run in
# parallel as separate slots) ~60 min against the 24 h wall.
#   The caps are ~1.5x the measured wall, not 2x: b22 measured 50.5/53.8/61.0 min across its three
# seeds, so a cap must clear the SLOWEST seed, never the mean.
#
# PROVENANCE.  A baseline is only a baseline for the tree it ran on.  The `base` submission above ran
# on a cluster checkout one commit behind the local HEAD, which is why its seven p41_fo arms died at
# a pretrain gate that passes locally.  Before trusting a comparison, check that both tags report the
# same git_hash (`grep -h "Starting experiment" runs/regress_<tag>/*/out_0.log`) AND that the source
# snapshot matches: every run dir carries its own source.zip, so a real tree diff is one unzip away.
#
# WHAT THE TIERS COVER.
#   A  THE FIVE KEY EXPERIMENTS AT PRODUCTION SETTINGS, 3 SEEDS EACH.  These carry the scientific
#      verdict: p41 (massless gate, n/n0 is a pure solver-error meter), p41_fo (freeze-out relic
#      plateau), b22 (BEST Fig 3), b23 (BEST Fig 4 cannibal), nC (N_eff = 3.0341).  Three seeds is
#      what makes the comparison honest: cleanup that changes the RNG consumption order shifts a
#      single seed by its own MC noise, so the meter is "post mean inside the base seed band", not
#      "identical number".  If a refactor is RNG-neutral the arms reproduce to ~1e-12 and that is the
#      stronger signal -- the collector reports both.
#   B  CHEAP FULL-WINDOW ANCHORS WITH EXACT KNOWN ANSWERS.  Run A (T_EM/T0 against the entropy
#      bisection) and Run B (N_eff = 3 EXACTLY; the T_EM sector is noise-free and em_closure reports
#      Q_fitted-Q ~ 0).  Nothing here is statistical: a move is a bug, and both arms cost under 5 min.
#   C  EXPERIMENT-CLASS COVERAGE.  One quick arm per experiment class / particle representation that
#      tier A does not reach: detbal (no march, both optimizer groups), phi4_n (multi-species),
#      phi4_1_nlo (thermal mass + MC loop integral + implicit_euler/fixed), the trainable
#      (T, mu) EquilibriumParticle configs, neff_mixing, the neff_iia point and 2-D conditional
#      configs (MLP heads, discrete condition strata, a 2-axis prior), the two t_max=0 collision-benchmark
#      configs (npz export + the semi-analytic overlay), and best_2to2_rho (coupling-conditional).
#   D  THE OPTION MATRIX, carried on p41 because it costs ~1 min.  Every branch a cleanup pass is
#      likely to call "unused" gets exercised once: the two non-default integrators, fixed stepping,
#      the cfl guard off, plain Picard, pins off, no pin debiasing, stratified draws, all three
#      g_measure values, all four non-default natgrad solvers, the MLP head, the explicit hermgauss
#      moment rule, and the four Picard exit knobs.  These arms are CRASH-AND-DRIFT tests, not
#      accuracy tests -- p41 is the massless gate, so several are near-inert there by construction.
#      What they protect is that the branch still exists and still produces the number it produced
#      before.
#   E  THE SAME THREE STRUCTURAL KNOBS ON A CARRIER WHERE THEY BITE.  p41_fo is stiff and its number
#      pin is load-bearing (freeze-out drives n hard), so pins-off / plain-Picard / bdf2 there ARE
#      accuracy tests, and their base-tag numbers are worth reading on their own.
#   F  THE MADNIS COLLISION FLOW: gd and natgrad training, 2->2 and 2->3 kinematics, the neff
#      conditioning path, and a non-default train_fraction.  NOTE these arms abort at CUDA teardown
#      (exit 134) AFTER writing every output; the wrapper below treats 134 as success and the
#      collector gates on "Finished experiment" in the log, not on the exit code.
#   G  gpus=0.  The CPU path is the one that silently rots when device handling is refactored.  Its
#      meter is self-comparison against the previous CPU run, NOT agreement with the GPU arm (the
#      reduction order differs).
#
#   NOT COVERED HERE, on purpose: the multi-GPU data-parallel path (single-process is what every arm
#   runs, and that is beans/distributed.py's own design invariant anyway); warm_start_idx, which needs
#   a prior run's states/ and stays a manual check.
# ===================================================================================================

#SBATCH --partition=a30
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=62G
#SBATCH --chdir=/remote/gpu06/spinner/beans
#SBATCH -t 24:00:00
#SBATCH --array=1-62
#SBATCH --job-name=regress

# --- submission: claim the next free index, then hand it to sbatch -----------------------------------
# Run this file DIRECTLY (`./regress.sh`, not `sbatch regress.sh`).  It resolves the lowest unused
# runs/regress_NNN, re-submits itself with that tag exported, and exits.  The index has to be resolved
# here, ONCE, on the submit side: 62 array tasks each scanning runs/ would race and disagree, and a
# per-task index would scatter one submission across 62 directories.
# Extra arguments pass through to sbatch, so `./regress.sh --array=33-56` works.  REGRESS_TAG=<name>
# still overrides the index outright when you want a spoken-for name.
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" && -z "${REGRESS_DRYRUN:-}" ]]; then
  self=$(readlink -f "${BASH_SOURCE[0]}")   # resolve BEFORE the cd, else a relative invocation breaks
  cd "$(dirname "$self")" || exit 1         # the repo root, whatever directory you called this from
  command -v sbatch >/dev/null || {
    echo "regress: no sbatch on this host -- submit from the cluster login node" >&2; exit 1; }
  if [[ -z "${REGRESS_TAG:-}" ]]; then
    next=1
    for d in runs/regress_[0-9][0-9][0-9]; do          # unmatched glob stays literal -> -d fails
      [[ -d $d ]] || continue
      idx=$((10#${d##*regress_}))                      # 10# so 008 is not read as octal
      (( idx >= next )) && next=$((idx + 1))
    done
    REGRESS_TAG=$(printf '%03d' "$next")
  elif [[ -e "runs/regress_$REGRESS_TAG" ]]; then
    # only reachable with an EXPLICIT REGRESS_TAG (the auto-index cannot collide). Legitimate when
    # redoing individual arms whose directories you deleted, so it is a notice, not an error --
    # base_experiment still refuses, per arm, for the ones that are still there.
    echo "regress: runs/regress_$REGRESS_TAG exists -- arms with a surviving directory will abort"
  fi
  mkdir -p "runs/regress_$REGRESS_TAG" || exit 1   # slurm needs --output's directory to exist
  echo "regress: submitting as runs/regress_$REGRESS_TAG"
  exec sbatch --export=ALL,REGRESS_TAG="$REGRESS_TAG" \
    --output="runs/regress_$REGRESS_TAG/slurm-%A_%a.out" "$@" "$self"
fi

set -f   # no pathname expansion: bracket list overrides ([10000]) are glob patterns to bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=venv/bin/python
# SLURM_ARRAY_JOB_ID is the fallback for a bare `sbatch regress.sh`: unique per submission and shared
# by every task in the array, so the arms still land together even without the submit-side index.
TAG=${REGRESS_TAG:-${SLURM_ARRAY_JOB_ID:-manual}}
EXP=regress_$TAG
# A tag is single-use: base_experiment aborts on an existing run directory.  The auto-index makes that
# a non-issue for a whole submission; to redo INDIVIDUAL arms, delete just those
# runs/regress_$TAG/<arm>/ directories and re-submit those array indices into the same tag.

# --- reusable override fragments --------------------------------------------------------------------
NPZ="evaluation.march_npz_dir=runs/$EXP/npz"                     # neff march-curve export
CNPZ="evaluation.collision_npz_dir=runs/$EXP/npz"                # best t_max=0 collision export; MUST
                                                                 # be overridden -- the shipped value
                                                                 # is paper/, which these arms would
                                                                 # otherwise silently overwrite
NSHORT="evolution.logx_max=-2.5"                                  # neff smoke window: x0 = 1e-2 -> 8e-2
MAD="collision.madnis.enabled=true collision.madnis.pretrain.enabled=true"

# name | config | seed | cap[min] | overrides
TASKS=(
  # === TIER A -- the five key experiments, production settings, 3 seeds ==============================
  "A_p41_s0     | phi4_1                | 0 | 10 |"
  "A_p41_s1     | phi4_1                | 1 | 10 |"
  "A_p41_s2     | phi4_1                | 2 | 10 |"
  "A_p41fo_s0   | phi4_1_freezeout      | 0 | 35 |"
  "A_p41fo_s1   | phi4_1_freezeout      | 1 | 35 |"
  "A_p41fo_s2   | phi4_1_freezeout      | 2 | 35 |"
  "A_b22_s0     | best_2to2             | 0 | 90 |"
  "A_b22_s1     | best_2to2             | 1 | 90 |"
  "A_b22_s2     | best_2to2             | 2 | 90 |"
  "A_b23_s0     | best_2to3             | 0 | 35 |"
  "A_b23_s1     | best_2to3             | 1 | 35 |"
  "A_b23_s2     | best_2to3             | 2 | 35 |"
  "A_nC_s0      | neff_runC             | 0 | 45 | $NPZ evaluation.march_npz_name=A_nC_s0"
  "A_nC_s1      | neff_runC             | 1 | 45 | $NPZ evaluation.march_npz_name=A_nC_s1"
  "A_nC_s2      | neff_runC             | 2 | 45 | $NPZ evaluation.march_npz_name=A_nC_s2"

  # === TIER B -- exact-answer anchors, full window, cheap ============================================
  "B_nA_s0      | neff_emonly           | 0 | 10 | $NPZ evaluation.march_npz_name=B_nA_s0"
  # runB marches logx -7 -> 5 at a FIXED dlogx=0.01: 1200 steps at ~2s, no adaptivity to shorten it.
  # 43min of march + a |C/H| walk that visits every one of those 1200 steps at ~43/min = 28min more;
  # at 50 the walk was cut after one decade of x and the arm scored as unfinished.
  "B_nB_s0      | neff_runB             | 0 | 90 | $NPZ evaluation.march_npz_name=B_nB_s0"
  "B_nB_s1      | neff_runB             | 1 | 90 | $NPZ evaluation.march_npz_name=B_nB_s1"

  # === TIER C -- experiment-class / representation coverage, quick ===================================
  "C_detbal_ng  | detbal                | 0 | 15 | training.iterations=400 training.validate_interval=100 evaluation.nsamples=20000"
  "C_detbal_gd  | detbal                | 0 | 15 | training=gd training.iterations=2000 training.batchsize=2000 training.nsamples=2000 training.validate_interval=500 evaluation.nsamples=20000"
  "C_p4n2       | phi4_n                | 0 | 15 |"
  "C_p4n3el     | phi4_n                | 0 | 25 | model.num_particles=3 model.processes=elastic"
  "C_p41nlo     | phi4_1_nlo            | 0 | 15 |"
  "C_p41equi    | phi4_1_equi           | 0 | 15 |"
  "C_p41foequi  | phi4_1_freezeout_equi | 0 | 30 |"
  "C_nCfd       | neff_runC_fd          | 0 | 20 | $NSHORT $NPZ evaluation.march_npz_name=C_nCfd"
  "C_mix        | neff_mixing           | 0 | 30 | model.background.coupling=true evolution.logx_min=-2.3 evolution.logx_max=-1.8 evolution.error_norm.rtol=1e-4 electron_particle.quadrature=hermgauss electron_particle.num_quad=64"
  # 80min for a 105-step short window: the point config runs a 128x5 net with condition_dim=0 on the
  # naive solver unchunked (~37s/step), which is why it is SLOWER than the 2-D arm below
  "C_iia        | neff_iia              | 0 | 80 | $NSHORT $NPZ evaluation.march_npz_name=C_iia"
  # rho2d composes neff_iia_rho, so it covers the discrete-mass strata, both MLP heads and the
  # the product support of a 2-axis prior -- i.e. the per-stratum pin rows on a 2-D prior.  C_b22rho covers the
  # 1-D support on the other experiment.  A separate neff_iia_rho arm would be ~15 min for no extra
  # code path.
  # 35min got 90% of the march (96 of ~107 steps) and none of the walk; ~31min of stepping + walk -> 75.
  "C_iia2d      | neff_iia_rho2d        | 0 | 75 | $NSHORT $NPZ evaluation.march_npz_name=C_iia2d"
  "C_b22coll    | best_2to2_collision   | 0 | 15 | $CNPZ evaluation.nsamples_collision=[10000]"
  "C_b23coll    | best_2to3_collision   | 0 | 15 | $CNPZ evaluation.nsamples_collision=[10000]"
  "C_b22rho     | best_2to2_rho         | 0 | 35 | evolution.t_max=4000"

  # === TIER D -- the option matrix, carried on p41 (~1 min/arm) ======================================
  # Stepper branches
  "D_bdf2       | phi4_1 | 0 |  8 | evolution.integrator=bdf2"
  "D_ieuler     | phi4_1 | 0 |  8 | evolution.integrator=implicit_euler evolution.step_control=fixed"
  "D_fixed      | phi4_1 | 0 |  8 | evolution.step_control=fixed"
  "D_nocfl      | phi4_1 | 0 |  8 | evolution.cfl_guard=null"
  # Picard exit / solve branches
  "D_nopatankar | phi4_1 | 0 |  8 | picard.use_patankar=false"
  "D_innertol   | phi4_1 | 0 |  8 | picard.inner_tol=0.1"
  "D_fixediters | phi4_1 | 0 |  8 | picard.fixed_iters=3"
  "D_miniters   | phi4_1 | 0 |  8 | picard.min_iters=1"
  "D_pinexit    | phi4_1 | 0 |  8 | picard.pin_on_exit=true"
  # Pin-channel branches
  "D_nopins     | phi4_1 | 0 |  8 | training.pin_number=false training.pin_energy=false"
  "D_numonly    | phi4_1 | 0 |  8 | training.pin_energy=false"
  # Outer-draw / measure branches
  "D_strat      | phi4_1 | 0 |  8 | training.stratified=true"
  "D_geta       | phi4_1 | 0 |  8 | training.g_measure=eta"
  "D_genergy    | phi4_1 | 0 |  8 | training.g_measure=energy"
  # natgrad solver branches (naive is the tier-A default)
  "D_gram       | phi4_1 | 0 |  8 | training=natgrad_gram"
  "D_assembled  | phi4_1 | 0 |  8 | training=natgrad_assembled"
  "D_truncated  | phi4_1 | 0 |  8 | training=natgrad_truncated"
  # gate_strict=false is REQUIRED here, not a workaround: the plain-gradient probe has no natural step
  # scale and does not reach the x0 equilibrium in 1500 iterations at lr=3e-4 (measured n/n_eq=1.322
  # against the 0.1% gate).  The arm exists to prove GradientSolver still assembles and marches, so
  # the gate is deliberately downgraded to a warning; its n/n0 is NOT an accuracy meter.
  "D_gradient   | phi4_1 | 0 | 12 | training=natgrad_gradient pretrain.gate_strict=false"
  # Head / quadrature branches
  "D_mlp        | phi4_1 | 0 | 12 | particle0.force_mlp=true training=natgrad_gram"
  # hermgauss only: p41 is massless, where the `adaptive` default already collapses to laguerre, so a
  # laggauss arm would re-run the default rule under a different name.  hermgauss is the branch that
  # actually differs here, and neff's electron carries the explicit-laggauss side in tiers A/B.
  "D_hermgauss  | phi4_1 | 0 |  8 | particle0.generator_kwargs.quadrature=hermgauss"

  # === TIER E -- the structural knobs on a carrier where they bite ===================================
  "E_fo_nopins     | phi4_1_freezeout | 0 | 35 | training.pin_number=false training.pin_energy=false"
  "E_fo_nopatankar | phi4_1_freezeout | 0 | 35 | picard.use_patankar=false"
  "E_fo_bdf2       | phi4_1_freezeout | 0 | 35 | evolution.integrator=bdf2"

  # === TIER F -- the madnis collision flow (expect exit 134 at teardown; see the header) =============
  "F_b22_mad_gd | best_2to2 | 0 | 40 | $MAD evolution.t_max=4000 collision.madnis.training.init_seed=0"
  "F_b22_mad_kl | best_2to2 | 0 | 50 | $MAD evolution.t_max=4000 collision.madnis.training.init_seed=0 collision.madnis.loss=kl"
  "F_b22_mad_tf | best_2to2 | 0 | 40 | $MAD evolution.t_max=4000 collision.madnis.training.init_seed=0 collision.madnis.training.train_fraction=0.05"
  "F_b23_mad_gd | best_2to3 | 0 | 30 | $MAD evolution.t_max=4000 collision.madnis.training.init_seed=0"
  "F_nC_mad_gd  | neff_runC | 0 | 40 | $MAD $NSHORT collision.madnis.training.init_seed=0 $NPZ evaluation.march_npz_name=F_nC_mad_gd"

  # === TIER G -- the CPU path ========================================================================
  "G_cpu        | phi4_1 | 0 | 40 | gpus=0 training.batchsize=100 training.iterations=300 collision.nsamples=100 evaluation.nsamples=100"
)

# --- dry run: compose every task's config, launch nothing -------------------------------------------
if [[ -n "${REGRESS_DRYRUN:-}" ]]; then
  bad=0
  for i in "${!TASKS[@]}"; do
    IFS='|' read -r name config seed cap overrides <<< "${TASKS[$i]}"
    name=$(echo "$name" | xargs); config=$(echo "$config" | xargs); seed=$(echo "$seed" | xargs)
    if out=$($PY run.py --config-name="$config" exp_name="$EXP" seed="$seed" run_name="$name" \
              $overrides --cfg job --resolve 2>&1); then
      # nothing may be written outside runs/: the two *_collision configs ship collision_npz_dir=paper
      # and would otherwise overwrite the paper's reference dataset on every submission
      stray=$(printf '%s\n' "$out" | grep -E '^[[:space:]]*(collision|march)_npz_dir:' \
                | grep -vE ':[[:space:]]*(null|runs/)')
      if [[ -n "$stray" ]]; then
        printf 'FAIL %-3d %s -- writes outside runs/:%s\n' "$((i + 1))" "$name" \
               " $(echo "$stray" | tr -s ' \n' ' ')"
        bad=$((bad + 1))
      else
        printf 'ok   %-3d %s\n' "$((i + 1))" "$name"
      fi
    else
      printf 'FAIL %-3d %s\n%s\n' "$((i + 1))" "$name" "$(echo "$out" | tail -12)"
      bad=$((bad + 1))
    fi
  done
  echo "--- ${#TASKS[@]} tasks, $bad failed to compose or would write outside runs/ ---"
  exit $((bad > 0))
fi

n=${#TASKS[@]}
if (( SLURM_ARRAY_TASK_ID < 1 || SLURM_ARRAY_TASK_ID > n )); then
  echo "unknown SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID (have $n tasks)" >&2; exit 1
fi
IFS='|' read -r name config seed cap overrides <<< "${TASKS[$((SLURM_ARRAY_TASK_ID - 1))]}"
name=$(echo "$name" | xargs); config=$(echo "$config" | xargs)
seed=$(echo "$seed" | xargs); cap=$(echo "$cap" | xargs)

echo "=== regress $TAG task $SLURM_ARRAY_TASK_ID/$n: $name (config=$config seed=$seed cap=${cap}min) ==="

# Output containment, re-checked per task so it holds even when the dry run was skipped: the suite
# writes ONLY under runs/regress_$TAG.  The two *_collision configs ship collision_npz_dir=paper, so a
# row that lost its $CNPZ override would silently overwrite the paper's reference dataset.
cfg_dump=$($PY run.py --config-name="$config" exp_name="$EXP" seed="$seed" run_name="$name" \
  $overrides --cfg job --resolve 2>&1)
stray=$(printf '%s\n' "$cfg_dump" | grep -E '^[[:space:]]*(collision|march)_npz_dir:' \
          | grep -vE ':[[:space:]]*(null|runs/)')
if [[ -n "$stray" ]]; then
  echo "=== $name REFUSED: would write outside runs/ --$(echo "$stray" | tr -s ' \n' ' ') ==="
  exit 0
fi

# No `set -e`: a CUDA madnis run aborts at teardown with 134 (SIGABRT) after every output is on disk,
# and timeout returns 124.  Both are reported rather than swallowed, and the real completeness gate is
# the "Finished experiment" line in the run's own log, which the collector checks.
timeout "${cap}m" $PY run.py --config-name="$config" \
  exp_name="$EXP" seed="$seed" run_name="$name" \
  $overrides
rc=$?
case $rc in
  0)   echo "=== $name OK ===" ;;
  134) echo "=== $name OK (exit 134 = madspace CUDA teardown abort, outputs are written) ===" ;;
  124) echo "=== $name TIMEOUT after ${cap}min ===" ;;
  *)   echo "=== $name FAILED rc=$rc ===" ;;
esac
exit 0   # never fail the array slot: the collector decides pass/fail from the outputs
