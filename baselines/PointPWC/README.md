# PointPWC-Net baseline

Supervised scene-flow baseline: PointPWC-Net (Wu et al., ECCV 2020), trained
from scratch on Deform360's train split. No pretrained weights.

This is a reimplementation in plain PyTorch, not the official code: the official
repo (github.com/DylanWusee/PointPWC) needs PyTorch 1.5 and compiled CUDA ops.
It follows the paper's design (4-level pyramid, patch-to-patch cost volume,
warping, multi-scale loss with alpha = 0.02/0.04/0.08/0.16). Neighbour sums are
replaced by means, plus a LayerNorm after each PointConv layer, to keep it
stable (see the top of `pointpwc.py`).

PointPWC-Net predicts motion only. Its stiffness is eval_flow's formula
k = mu / E_arap on its predicted flow.

Run from the repo root:

    # train (stops cleanly before --time-limit minutes; rerun to resume)
    python baselines/PointPWC/train_pointpwc.py --root /path/to/deform360/processed \
        --out ckpt/pointpwc --time-limit 460

    # score with eval_flow.py's harness (same options, same pairs)
    python baselines/PointPWC/eval_pointpwc.py --ckpt ckpt/pointpwc_best.pt --split test

| file | what |
|---|---|
| `pointpwc.py` | the network and its multi-scale loss |
| `train_pointpwc.py` | training on whatever train-split recordings are on disk |
| `eval_pointpwc.py` | runs eval_flow.py with PointPWC-Net in the `trained` slot, saved as `pointpwc` |
