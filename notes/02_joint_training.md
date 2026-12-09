# 02 — Train the motion and stiffness networks jointly

**Status:** planning — active

## The question

Replace the per-pair test-time optimization with a **model trained across pairs**, in
which the motion network and the stiffness network are learned together. What would be
true if this worked: a single forward pass predicts flow *and* a stiffness field on an
object the network has never seen.

## Why this is a real change, not a tweak

The current method learns nothing. For every pair, `solve_pair` builds a fresh
`Neural_Prior`, fits it for up to `--iters` Adam steps against Chamfer + cycle, and
throws it away. There is no checkpoint, no epoch loop and no training script anywhere
in the repo.

**The motion network cannot be trained as written.** `nsfp/model.py`'s `Neural_Prior` is
`xyz -> flow`: eight 128-wide layers, input `(B,N,3)`, output `(B,N,3)`. It **never sees
`pc2`**. The correspondence information enters only through the Chamfer loss during the
per-pair fit, which means the *weights are the flow field* for that one pair. There is
nothing in them to transfer to another pair. `StiffnessMLP` has the same shape
(`xyz -> log k`) and the same problem.

So "changing the motion MLP" is the whole task: a coordinate MLP has to become a network
that **ingests both clouds** and outputs flow. That is the first decision to make, and
everything else follows from it.

## Why it might work

Two reasons, and they are different in kind.

1. **A cross-object prior is information the per-pair fit can never access.** Stiffness
   is not identifiable from one pair's kinematics — see
   [01_stress_from_accel.md](01_stress_from_accel.md) and the rho = +0.305 result in the
   folder README. A trained network has a second source: having watched 149 classes
   deform, it can recognise that something *looks and moves like* cloth and carry that
   to an unseen object. No amount of optimization on a single pair can do this.
2. **The data is already there and unused.** `dataloader.py` was built for training and
   has never been used that way: class-disjoint splits (149 train classes, 1,298
   episodes, 181,741 frames), `set_epoch`, worker seeding, augmentation. Flow labels are
   **exact** and sit in every batch as `b["flow"]` — currently read for scoring only,
   never trained on.

The class-disjoint split is also the defence against the obvious cheat. A model could
learn to predict stiffness from object identity rather than from motion, which would
score well while learning no physics. `protocol="object"` is the default and holds test
objects out entirely, so that failure is at least detectable.

## What has to change

| | now | after |
|---|---|---|
| motion net | `Neural_Prior`, `xyz -> flow`, sees one cloud | encoder over both clouds — **to be decided** |
| stiffness net | `StiffnessMLP`, `xyz -> log k` | shares the encoder, or stays coordinate-only — **open** |
| flow loss | Chamfer + cycle, unsupervised | supervised EPE against `b["flow"]`; Chamfer/cycle optional |
| stiffness loss | ARAP penalty | **open — this is the crux, see below** |
| solver | `solve_pair` / `solve_batch` | a training loop; these are replaced, not extended |
| eval | arms `zero` / `nsfp` / `joint` | add a `trained` arm; keep `nsfp` as the TTO baseline |

`eval_flow.py` stays — it is split-level, arm-based and resumable, and the trained model
becomes one more arm. The metric caveats it already encodes (AccS/AccR saturate, quote
EPE and the motion-masked angle) carry over unchanged.

## The crux, to settle before any code

**Training does not by itself fix the identifiability problem.** If the stiffness head's
only training signal is the same ARAP penalty, the model learns to predict the same
confounded quantity — strain, not stiffness — only amortized across objects and faster
at inference. The sanity-check failure would follow the model into training and be
harder to see, because a trained net's output is smooth and confident either way.

So the gain has to come from one of:

- **(a)** the cross-object prior above — the network infers stiffness from appearance and
  motion *pattern*, which is legitimate and testable on held-out classes; or
- **(b)** a better per-pair signal to train against — i.e. note 01's stress term; or
- **(c)** both, which is the likely answer.

Deciding which is the point of this planning round. If the answer is (a) alone, we
should say so plainly, because then the method is "learned stiffness prior", not
"stiffness recovered from flow", and the proposal's framing changes.

## Open questions

1. **What does the stiffness head train against?** The crux above. Nothing else is
   decidable until this is.
2. **Motion architecture.** Encoder over both clouds — what kind, and how much of it do
   we write versus borrow.
3. **Does the two networks' coupling survive?** Today `k` feeds back into the flow
   through `lam_arap * mean(k * E_arap)`. In a trained model, does that stay a loss term,
   become an architectural coupling (shared features), or disappear?
4. **Does TTO stay?** As a baseline it must — `nsfp` is the honest comparison. As a
   *test-time refinement* on top of the trained prediction is a separate question.
5. **Compute.** 1,298 training episodes, and nothing in this repo has ever run a training
   loop. Needs a real estimate before committing.

## How we'd know it worked

- **Flow:** beat the TTO baseline on val — nsfp **1.30 mm** EPE, from
  `results/eval_val.json` — on held-out classes, at a fraction of the inference cost.
  A trained model that only matches 1.30 mm but runs in one forward pass is already a
  result worth having.
- **Stiffness:** the same two checks as the other notes, via `stiffness_sanity.py` —
  temporal rho well clear of +0.305 and never negative, and a class ordering that stops
  putting `010-orange-cloth` stiffest and `129-pack-coaster-cloth` softest.
- **The cheat check:** performance must not collapse between train classes and held-out
  test classes. If it does, the stiffness head memorised objects.
