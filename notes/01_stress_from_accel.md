# 01 — Inverse-dynamics residual: recover the stress side

**Status:** idea

## The question

`strain = stress / E`. We measure strain and call it stiffness. Can we measure the
stress term too, so that `E` is actually identifiable?

## Why it might work

The dataset publishes `vels` on **every** frame at 30 fps alongside `pts`, and the
particles are tracked. So accelerations are available exactly, by finite differences of
a quantity that is itself exact — no estimation step, no noise model.

Acceleration is force. For a particle, `m*a = f_internal + f_external`, where
`f_internal` is the elastic response (a function of `E` and the local strain) and
`f_external` is gravity plus contact. The gripper's contact force is unknown but
**localized at the gripper**, so for particles away from it the balance is closed:
gravity is known, and everything else is the internal elastic force.

That gives an independent handle on stress to pair with the strain already computed.
The concrete gain is not just a better estimate — it is that **unloaded regions become
identifiable**. Today a point with `f ~ 0` and `eps ~ 0` is indistinguishable from a
genuinely stiff point and silently reads as stiff. With both sides measured it reads as
`0/0`, i.e. *unsupported*, and can be excluded instead of corrupting the ordering. That
specific confusion is what is wrong with the current class ordering.

## What it costs

The largest of the three ideas. It replaces or augments `arap_energy` in
`stiffness_mlp.py` with a momentum residual, which means:

- a per-particle mass or density assumption (unknown — keeps `E` relative, as it already
  is);
- a constitutive model linking `E` and local strain to `f_internal`. `synth_fem.py`
  already implements stable Neo-Hookean forces on a tet mesh and is the obvious
  reference, but real Deform360 clouds have no mesh, so the force model has to be
  written against the kNN graph instead;
- identifying and masking gripper-contact particles, which the point clouds alone do not
  label. The `robot` download kind carries the gripper trajectory and is not currently
  pulled.

## How we'd know it worked

Same two checks as 01, run through `stiffness_sanity.py`:

- **temporal rho** clear of 0.305 and never negative;
- **class ordering** becomes physically defensible — cloth and thread soft, banana and
  coasters stiff. This is the check that matters, because it is the one the strain-only
  formula fails in a way that cannot be explained by noise.

Plus one new diagnostic this idea makes possible: the fraction of points flagged
*unsupported*. If that is near zero the force side is not actually informative.

## Open issues

- Still only relative `E`: mass and density are unknown and scale out.
- Damping is unmodelled and would be absorbed into `E`.
- Contact with the table is a second unmodelled external force, not just the gripper.
  `synth_fem.py`'s sticky-table contact is a reference for the synthetic case but says
  nothing about the real one.
- Whether this belongs in the per-pair optimization at all, or is a post-hoc estimate
  computed from a finished flow field, is open — and is the same question 01 raises.
- Needs the `robot` kind downloaded to mask contact particles properly. Without it, a
  crude proxy is to exclude the most-accelerating particles, which is circular.
