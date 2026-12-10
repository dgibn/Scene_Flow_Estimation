#!/bin/bash
#SBATCH --job-name=sf_eval
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/Scene_Flow_Estimation/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/Scene_Flow_Estimation/logs/%x_%j.err
#
# Scene-flow VAL / TEST evaluation -- eval_flow.py wrapper.
#
# Walks --max-pairs pairs of the split with the `zero` and `trained` arms,
# accumulates POINT-WISE, and writes results/eval_<split>.json.  The trained
# arm needs the checkpoint prefix train.py wrote (it reads <ckpt>_cfg.json).
#
#   USAGE
#     sbatch bash_scripts/run_eval.sh val  --trained-ckpt ckpt/run
#     sbatch bash_scripts/run_eval.sh test --trained-ckpt ckpt/run --max-pairs 512
#     sbatch bash_scripts/run_eval.sh synthetic <dir> --trained-ckpt ckpt/run   # + stiffness RMSE
#     bash   bash_scripts/run_eval.sh smoke                  # zero arm only, CPU, runs anywhere
#     bash   bash_scripts/run_eval.sh val --trained-ckpt ckpt/run --dry-run
#
#   Anything after the mode is forwarded to eval_flow.py verbatim.
#   Use --resume to extend a JSON rather than restarting it.
#
#   METRICS: EPE, Acc5, Acc10, theta -- plus, because Acc5/Acc10 SATURATE on
#   this dataset (0.05 m thresholds against ~4 mm motion) and theta is diluted
#   by pi/2 filler on non-moving points, the informative variants acc5_rel /
#   acc10_rel / angle_moving.  eval_flow.py's docstring explains both.  On
#   synthetic data it also reports RMSE of predicted stiffness k against the
#   planted Young's modulus, in log-Pa after removing the one unidentifiable
#   scale factor (`rmse_log`).
set -euo pipefail

REPO=/projects/vig/divs/Scene_Flow_Estimation
PY="$REPO/env/bin/python"                      # in-repo conda env
DATA_ROOT="${DEFORM360_ROOT:-/scratch/gupta.divyam/deform360_processed/processed}"

MODE="${1:-val}"; shift || true
DRY=0; FORCE_CPU=0
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY=1; shift ;;
        --cpu)     FORCE_CPU=1; shift ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done

NEEDS_DATA=1
case "$MODE" in
    val|test|train|all)
        ARGS=(--split "$MODE" --batch-size 2 --num-points 2048 --frame-gap 5
              --max-pairs 32) ;;
    synthetic)
        SROOT="${EXTRA[0]:-$REPO/data/synthetic_data}"
        [[ ${#EXTRA[@]} -gt 0 ]] && EXTRA=("${EXTRA[@]:1}")
        ARGS=(--synthetic-root "$SROOT" --batch-size 2 --num-points 2048
              --frame-gap 5 --max-pairs 32)
        NEEDS_DATA=0 ;;
    smoke)
        SROOT="${EXTRA[0]:-$REPO/data/synthetic_data}"
        [[ ${#EXTRA[@]} -gt 0 ]] && EXTRA=("${EXTRA[@]:1}")
        ARGS=(--synthetic-root "$SROOT" --batch-size 1 --num-points 256
              --arms zero --max-pairs 2 --num-workers 0
              --out "$REPO/results/smoke.json")
        NEEDS_DATA=0; FORCE_CPU=1 ;;
    *) echo "FATAL: unknown mode '$MODE' (val|test|train|all|synthetic|smoke)"; exit 1 ;;
esac
ARGS+=("${EXTRA[@]+"${EXTRA[@]}"}")

# ---- pre-flight ----------------------------------------------------------
[[ -x "$PY" ]] || { echo "FATAL: no interpreter at $PY"; exit 1; }
"$PY" -c "import torch" || { echo "FATAL: torch not importable in $PY"; exit 1; }

if [[ "$MODE" == "synthetic" || "$MODE" == "smoke" ]]; then
    if [[ -z "$(find "$SROOT" -name 'stiffness.npz' -print -quit 2>/dev/null)" ]]; then
        echo "FATAL: no stiffness.npz under $SROOT -- there is no stiffness ground"
        echo "       truth to score against.  Generate it first:"
        echo "         $PY data/synth_fem.py --out $SROOT --points 2048"
        exit 1
    fi
fi

# The point clouds were deleted from /scratch once before (2026-11-04): the
# sidecars survived and the loader dies later, at the first np.load.  Catch it here.
if [[ $NEEDS_DATA -eq 1 ]]; then
    [[ -d "$DATA_ROOT" ]] || { echo "FATAL: Deform360 root not found: $DATA_ROOT"; exit 1; }
    if [[ -z "$(find "$DATA_ROOT" -name '*.npz' -print -quit 2>/dev/null)" ]]; then
        echo "FATAL: $DATA_ROOT has no .npz frames -- the pcd_clean/ dirs are empty."
        echo "       Re-pull: $PY data/download_deform360.py --all-classes --kinds pcd_tar \\"
        echo "                --extract --delete-tars --dest \$(dirname $DATA_ROOT) ..."
        exit 1
    fi
    export DEFORM360_ROOT="$DATA_ROOT"
fi

# The login node (explorer-02) has no GPU and SIGKILLs heavy Python (exit 137).
if [[ -z "${SLURM_JOB_ID:-}" && "$MODE" != "smoke" && $DRY -eq 0 && $FORCE_CPU -eq 0 ]]; then
    if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        echo "FATAL: no CUDA device and this is not a SLURM job."
        echo "       Use:  sbatch $0 $MODE ${EXTRA[*]+${EXTRA[*]}}"
        echo "       (mode 'smoke' runs on CPU anywhere; --cpu forces CPU here.)"
        exit 1
    fi
fi
[[ $FORCE_CPU -eq 1 ]] && ARGS+=(--cpu)

# ---- run -----------------------------------------------------------------
cd "$REPO"
mkdir -p logs results
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$REPO/logs/eval_${MODE}_${SLURM_JOB_ID:-local}_${STAMP}.log"

{
    echo "=== scene-flow evaluation ($MODE) ==="
    echo "date      : $(date -Is)"
    echo "host      : $(hostname)"
    echo "slurm job : ${SLURM_JOB_ID:-<none, running directly>}"
    echo "python    : $PY"
    echo "repo HEAD : $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo n/a)"
    echo "dirty     : $(git -C "$REPO" status --porcelain 2>/dev/null | tr '\n' ' ' || echo n/a)"
    echo "data root : ${DEFORM360_ROOT:-${SROOT:-<unused>}}"
    echo "gpu       : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1 || echo none)"
    echo "command   : $PY eval_flow.py ${ARGS[*]}"
    echo "====================================="
} | tee "$LOG"

if [[ $DRY -eq 1 ]]; then
    echo "--dry-run: stopping before execution." | tee -a "$LOG"
    exit 0
fi

# Unbuffered: each pair takes seconds and prints only when it finishes.
set +e
"$PY" -u eval_flow.py "${ARGS[@]}" 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
set -e

echo "exit $RC   log: $LOG" | tee -a "$LOG"
exit $RC
