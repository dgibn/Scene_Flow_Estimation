"""Figure: stiffness recovery score vs. motion error (go_nogo.py, synthetic data).

Numbers are the pooled per-object AUC from
    python3 tests/go_nogo.py --root data/synthetic_data --ref pair --gap 5 --noise <n>
Rerun those and update NOISE_MM / AUC if the data or settings change.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NOISE_MM = [0.0, 0.1, 0.25, 0.5, 1.0, 1.4]
AUC = [0.80, 0.65, 0.52, 0.47, 0.46, 0.46]
NSFP_MM = 1.45   # Neural Scene Flow Prior error on moving points, real validation pairs

plt.rcParams.update({"font.size": 10, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.axhline(0.75, color="tab:green", ls="--", lw=1)
ax.text(1.38, 0.765, "go threshold", color="tab:green", ha="right", va="bottom", fontsize=8)
ax.axhline(0.5, color="gray", ls=":", lw=1)
ax.text(1.38, 0.51, "chance", color="gray", ha="right", va="bottom", fontsize=8)
ax.axvline(NSFP_MM, color="tab:red", lw=1)
ax.text(NSFP_MM - 0.03, 0.88, "NSFP error\non real data", color="tab:red",
        ha="right", va="top", fontsize=8)
ax.plot(NOISE_MM, AUC, "o-", color="tab:blue", lw=1.6, ms=4)
ax.set_xlabel("Motion error added (mm)")
ax.set_ylabel("Stiffness score (AUC)")
ax.set_xlim(-0.05, 1.55)
ax.set_ylim(0.4, 0.9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("noise_sweep.pdf")
fig.savefig("noise_sweep.png", dpi=200)
print("wrote noise_sweep.pdf and noise_sweep.png")
