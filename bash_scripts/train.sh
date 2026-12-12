#!/bin/bash
#SBATCH --job-name=sf_train
#SBATCH --partition=jiang
#SBATCH --gres=gpu:2                  # one process per GPU, 16 pairs each
#SBATCH --exclude=d3167,d3169         # nodes whose CUDA init fails or hangs
#SBATCH --time=12:00:00               # 10 epochs; --resume continues from the last finished epoch
#SBATCH --cpus-per-task=16            # 6 data workers per GPU
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/Scene_Flow_Estimation/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/Scene_Flow_Estimation/logs/%x_%j.err
#
# Train the scene-flow model. Settings live at the top of train.py.
#
#   sbatch bash_scripts/train.sh run              # -> ckpt/run_motion.pt, run_stiffness.pt, run_cfg.json
#   sbatch bash_scripts/train.sh run --resume     # continue after a time-limit stop
#   sbatch --time=00:40:00 bash_scripts/train.sh smoke --smoke   # 2 GPUs, real model, 20 steps
#
# From inside the VS Code (OOD) session, submit with  env -u SLURM_JOB_ID -u SLURM_JOBID sbatch ...
# Then evaluate:  sbatch --exclude=d3167,d3169 bash_scripts/run_eval.sh test --trained-ckpt ckpt/run --max-pairs 512
set -euo pipefail

REPO=/projects/vig/divs/Scene_Flow_Estimation
PY=$REPO/env/bin/python
DATA_ROOT=${DEFORM360_ROOT:-/scratch/gupta.divyam/deform360_processed/processed}
export POINTCEPT_DIR=${POINTCEPT_DIR:-/scratch/gupta.divyam/Pointcept}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NAME=${1:?usage: train.sh <run-name> [--resume|--smoke]}; shift
OUT=$REPO/ckpt/$NAME
cd "$REPO"; mkdir -p logs ckpt

# don't overwrite a finished run by accident
if [[ -e ${OUT}_motion.pt && " $* " != *" --resume "* ]]; then
    echo "FATAL: ${OUT}_motion.pt exists. Use --resume or a new name."; exit 1
fi

# on a GPU job: make sure CUDA really works (some nodes fail or hang here); requeue if not
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    timeout 600 "$PY" -c "import torch; [torch.zeros(1, device=f'cuda:{i}') for i in range(torch.cuda.device_count())]; assert torch.cuda.device_count() == 2" \
        || { echo "FATAL: CUDA unusable on $(hostname), requeueing"; scontrol requeue "$SLURM_JOB_ID"; exit 1; }
fi

LOG=$REPO/logs/train_${NAME}_${SLURM_JOB_ID:-local}_$(date +%Y%m%d_%H%M%S).log
echo "host $(hostname)  job ${SLURM_JOB_ID:-local}  repo $(git rev-parse --short HEAD) dirty: $(git status --porcelain | wc -l) files" | tee "$LOG"
if [[ -z ${SLURM_JOB_ID:-} ]]; then           # not in a job: one process (e.g. --smoke on CPU)
    "$PY" -u train.py --root "$DATA_ROOT" --out "$OUT" --num_workers 0 "$@" 2>&1 | tee -a "$LOG"
else
    "$REPO/env/bin/torchrun" --standalone --nproc_per_node=2 train.py \
        --root "$DATA_ROOT" --out "$OUT" --num_workers 6 "$@" 2>&1 | tee -a "$LOG"
fi
