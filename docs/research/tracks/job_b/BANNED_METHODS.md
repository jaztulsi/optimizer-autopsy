# Banned methods

19 Dec 2026. A candidate is rejected if its core falls in any group below. The test is what it *does* to (w, m, v), not
what it is called.

## 1. Blunt step controls
Gradient clipping, ZClip, AdaGC, skipping a step, learning-rate schedules and cooldowns, rollback to a checkpoint.
*In this repo:* `baselines/clip.py`, `skip.py`, `zclip.py`, `Bskipstep`. *Why banned:* they act on the size of one step
and never ask what the state holds.

## 2. Moment resets and EMA filters
Setting m or v to zero, LayerCheck, a saved or shadow v̄ written back, SPAM's thresholds and periodic resets, robust or
trimmed averages (TAdam, AdaTerm, AdaShift). *Why banned:* they throw away good memory together with bad.

## 3. Window subtraction and one-step inversion
SWIFT, RML-1 undo, RML-2 probation, CWB, inverse Adam steps, clamping v so the step stays under 2/η. *Why banned:* they
need a log, or only cover the steps that were logged.

## 4. Attribution or group testing alone
AtP*, activation or state patching, delta debugging, Shapley values over tensors, conformal sets. *Why banned:* naming
where the damage is does not change it.

## 5. Treating w, m and v as independent lists of numbers
Any method that scores or edits each coordinate of each tensor separately. *Why banned:* the damage is a joint motion of
weights and momentum under v, so a coordinate-wise view cannot see phase, timing or pairing.

## Also closed, because our own plan already lists it
PLAN_V8 §5 (K1 to K11), Appendix A, and the 63 + 35 ideas in `master-research/output/04_ideas_ranked.md` and
`10_wave2_radical.md`.
