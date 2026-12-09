#!/bin/bash
#SBATCH --job-name=sf_tto
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/Scene_Flow_Estimation/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/Scene_Flow_Estimation/logs/%x_%j.err
#
# Scene-flow TEST-TIME OPTIMIZATION -- joint_nsfp.py wrapper.
#
# Nothing is trained across pairs.  For every pair of clouds a fresh
# Neural_Prior (+ its deep-copied inverse, + optionally a StiffnessMLP) is
# created, fitted for up to --iters Adam steps, scored, and thrown away.  There
# is no checkpoint and no epoch loop; "running the model" IS the optimization.
#
# joint_nsfp.main() solves the SAME batch twice -- stiffness=False (plain NSFP,
# the baseline) then stiffness=True (NSFP + stiffness penalty) -- and reports
# EPE and angle error for zero-flow / NSFP / NSFP+stiffness.
#
#   USAGE
#     sbatch run_tto.sh                             # real Deform360, defaults
#     sbatch run_tto.sh --split test --iters 2000   # any joint_nsfp.py flag
#     sbatch run_tto.sh --synthetic                 # built-in 2-material sphere
#     bash   run_tto.sh --smoke                     # 2-min check, run anywhere
#     bash   run_tto.sh --dry-run                   # print the command, run nothing
#
#   Flags before the first joint_nsfp.py flag are consumed by this script
#   (--smoke, --dry-run, --cpu); everything else is forwarded verbatim.
#
#   SCOPE: main() pulls ONE batch (next(iter(dl))) and stops.  This is a probe
#   of --batch-size pairs, not a sweep over the split.  Raise --batch-size to
#   see more pairs; cost is linear in it and main() pays it twice.
set -euo pipefail

REPO=/projects/vig/divs/Scene_Flow_Estimation
PY="$REPO/env/bin/python"                      # in-repo conda env; has pytorch3d 0.7.8
DATA_ROOT="${DEFORM360_ROOT:-/scratch/gupta.divyam/deform360_processed/processed}"

# joint_nsfp.solve_pair hardcodes warmup=200 and does not expose it on the CLI.
# The stiffness penalty, best-tracking and early stopping ALL start at step 200
# (`start = warmup if stiffness else 0`), so with --iters <= 200 best_diag is
# never written and main() dies with KeyError: 'nsfp_loss' AFTER doing the work.
# Verified 2026-11-16: --iters 30 crashes, --iters 230 is clean.
MIN_ITERS=201

SMOKE=0; DRY=0; FORCE_CPU=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke)   SMOKE=1; shift ;;
        --dry-run) DRY=1; shift ;;
        --cpu)     FORCE_CPU=1; shift ;;
        *) break ;;
    esac
done

if [[ $SMOKE -eq 1 ]]; then
    ARGS=(--synthetic --batch-size 1 --num-points 256 --iters 230 --early-patience 10000 "$@")
else
    ARGS=(--split val --batch-size 2 --num-points 2048 --frame-gap 5 --iters 1000 "$@")
fi

# ---- pre-flight ----------------------------------------------------------
[[ -x "$PY" ]] || { echo "FATAL: no interpreter at $PY"; exit 1; }
"$PY" -c "import torch, pytorch3d" || { echo "FATAL: torch/pytorch3d not importable in $PY"; exit 1; }

# Real-data mode only.  The point clouds were deleted from /scratch once before
# (2026-11-04): metadata.json and split.json survived, every pcd_clean/ was
# emptied, and the loader constructs fine and dies later at the first np.load.
# Catch that here instead.  Re-pull with download_deform360.py --kinds pcd_tar.
if [[ ! " ${ARGS[*]} " =~ " --synthetic " ]]; then
    [[ -d "$DATA_ROOT" ]] || { echo "FATAL: Deform360 root not found: $DATA_ROOT"; exit 1; }
    if [[ -z "$(find "$DATA_ROOT" -name '*.npz' -print -quit 2>/dev/null)" ]]; then
        echo "FATAL: $DATA_ROOT has no .npz frames -- the pcd_clean/ dirs are empty."
        echo "       Re-pull: $PY download_deform360.py --all-classes --kinds pcd_tar \\"
        echo "                --extract --delete-tars --dest \$(dirname $DATA_ROOT) ..."
        exit 1
    fi
    export DEFORM360_ROOT="$DATA_ROOT"          # dataloader.DEFAULT_ROOT reads this
fi

# The login node (explorer-02) has no GPU and SIGKILLs heavy Python (exit 137).
if [[ -z "${SLURM_JOB_ID:-}" && $SMOKE -eq 0 && $DRY -eq 0 ]]; then
    if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        echo "FATAL: no CUDA device and this is not a SLURM job."
        echo "       Use:  sbatch $0 $*"
        echo "       or:   srun --partition=jiang --gres=gpu:a6000:1 --cpus-per-task=8 \\"
        echo "                  --mem=64G --time=01:00:00 --pty bash $0 $*"
        echo "       (--smoke runs on CPU anywhere; --cpu forces CPU here.)"
        exit 1
    fi
fi
[[ $FORCE_CPU -eq 1 ]] && export CUDA_VISIBLE_DEVICES=""

# Guard the warmup landmine on whatever --iters actually survived the merge.
IT="$(printf '%s\n' "${ARGS[@]}" | grep -A1 -x -- '--iters' | tail -1 || true)"
if [[ -n "$IT" && "$IT" =~ ^[0-9]+$ && "$IT" -lt "$MIN_ITERS" ]]; then
    echo "FATAL: --iters $IT is at or below solve_pair's hardcoded warmup=200."
    echo "       The run would complete and then die with KeyError: 'nsfp_loss'."
    echo "       Use --iters >= $MIN_ITERS."
    exit 1
fi

# ---- run -----------------------------------------------------------------
cd "$REPO"
mkdir -p logs
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$REPO/logs/tto_${SLURM_JOB_ID:-local}_${STAMP}.log"

{
    echo "=== scene-flow test-time optimization ==="
    echo "date      : $(date -Is)"
    echo "host      : $(hostname)"
    echo "slurm job : ${SLURM_JOB_ID:-<none, running directly>}"
    echo "python    : $PY"
    echo "repo HEAD : $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo n/a)"
    echo "dirty     : $(git -C "$REPO" status --porcelain 2>/dev/null | tr '\n' ' ' || echo n/a)"
    echo "data root : ${DEFORM360_ROOT:-<synthetic, unused>}"
    echo "gpu       : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1 || echo none)"
    echo "command   : $PY joint_nsfp.py ${ARGS[*]}"
    echo "=========================================="
} | tee "$LOG"

if [[ $DRY -eq 1 ]]; then
    echo "--dry-run: stopping before execution." | tee -a "$LOG"
    exit 0
fi

# Unbuffered: the per-pair solve prints nothing until it finishes, so without
# this a running job looks hung.
set +e
"$PY" -u joint_nsfp.py "${ARGS[@]}" 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
set -e

echo "exit $RC   log: $LOG" | tee -a "$LOG"

# REMINDER (joint_nsfp.py's own docstring): scene_flow_metrics' Acc5/Acc10/
# outlier thresholds are 0.05/0.1/0.3 METRES, larger than any motion in this
# dataset (median 0.9 mm at frame_gap=1, 3.9 mm at gap 5), so they are
# trivially 1.0 and main() does not print them.  Quote EPE and angle error only.
exit $RC
