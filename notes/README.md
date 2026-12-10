# notes/

Design notes for the stiffness side of the project. One file per idea, numbered.
These are arguments in progress, not results — anything measured belongs in the
README, in `results/`, or in a commit message.

## Why this folder exists

`stiffness_sanity.py` (added in `08b306c`) checked whether `k = mu/E_arap` recovers
stiffness on real Deform360, using the dataset's **exact** tracked flow — so with no
flow error at all, which is the best case that can ever exist. Over the 9 val classes:

| check | result |
|---|---|
| rigid null (rotate + translate a real cloud) | `E_arap ~ 5e-28` — the ARAP implementation is correct |
| spatial coherence (`k` vs its neighbours' mean) | rho = **+0.85** — a smooth field, not per-point noise |
| **temporal consistency** (same particles, two disjoint windows of one episode) | rho = **+0.305** (sd 0.259, n=18), **negative in 3 of 18** |

A material property is constant. A per-point quantity that correlates at 0.3 with
itself on the same particles — and sometimes anti-correlates — is not measuring the
material. The class ordering agrees: `010-orange-cloth` comes out stiffest of the nine
and `129-pack-coaster-cloth` softest, with `062-banana` ranking softer than a plush
`090-sloth`.

The cause is that `E_arap` is **strain**, and `strain = stress / E`. The gripper loads
one region and the stress decays through the body, so a region can bend little because
nothing is pulling on it. Coherent in space but inconsistent in time is what "this
measures the deformation event, not the object" looks like.

So the next move is a design choice, and these notes are where that choice gets argued.

## Index

| note | idea | status |
|---|---|---|
| [01_stress_from_accel.md](01_stress_from_accel.md) | inverse-dynamics residual: get the stress side from `vels` | idea |
| [02_joint_training.md](02_joint_training.md) | **train** the motion and stiffness networks jointly, across pairs | planning — active |
| [SYNTHETIC.md](SYNTHETIC.md) | how-to: synthetic FEM data (`synth_fem.py`), its checks and the go/no-go results | reference |

**02 is the current direction.** It is a departure from the method as built: today
nothing is learned, and `Neural_Prior` cannot be trained across pairs because it never
sees `pc2` — its weights *are* the flow field for one pair. Replacing that coordinate
MLP with a network that ingests both clouds is the first decision.

The two notes are not alternatives. 01 is about what signal the stiffness term should be
computed from; 02 is about whether that term is optimized per pair or learned across
objects. 02's "crux" section is where they meet — training on the same ARAP penalty
would amortize the problem below rather than fix it.

## Template

Keep new notes to this shape so they stay comparable:

```markdown
# NN — <title>

**Status:** idea | testing | tested | rejected

## The question
One sentence. What would be true if this worked?

## Why it might work
The mechanism, not the hope.

## What it costs
Files touched, rough runtime, what it would break.

## How we'd know it worked
The specific number and the threshold. Say what result would kill the idea.

## Open issues
What is still unresolved, including anything that makes the idea unfalsifiable.
```

## House rules

- **No absolute scratch or home paths.** This folder is tracked and shared. The repo
  deliberately keeps them out — `DEFAULT_ROOT` in `dataloader.py` is a placeholder
  string for exactly this reason. Refer to the data root as `$DEFORM360_ROOT`.
- **Quote measurements, not recollections.** Every number here should be traceable to
  `results/`, a committed script, or a commit hash.
- **Record what would falsify the idea**, in the note, before running it.
