# Planned spikes: better methods (deep pass, 18 Dec 2026)

**The current plan is `planned_spikes_research_plan.md`; where they differ, that file wins.**

Research agent. Ideas and math only; nothing built, run or approved. Labels: [K] published, [M] my derivation, [S] speculative.
**Search boundary:** 2 web searches this pass, plus cycle 2's searches. Ten papers were downloaded but not yet read closely.
"Not found" means not found within that. The search stopped at 98% of the 5-hour usage limit.

## Finding 1: at beta2 = 0.95 there is little memory left to repair [M]
If a spike multiplies v by R, updates shrink until v forgets. Assuming updates scale as 1/sqrt(v) and normal gradients
afterwards, the total progress lost, in steps, is
    L = 2/(1 - beta2) * ln((1 + sqrt(R)) / 2)
**Correction, 18 Dec:** this is the stall law already in `docs/novelty/method.md` 2.3 (x = R - 1), not a new result.
(integral of 1 - (1 + (R-1)e^-u)^-1/2; continuous-time approximation). After waiting d steps, use R_d = 1 + (R-1) beta2^d.

| R = 10 | lost if repaired at once | still recoverable after 10 steps | after 50 |
|---|---|---|---|
| beta2 = 0.95 | 29 steps | 23 | 6 |
| beta2 = 0.99 | 147 | 139 | 111 |
| beta2 = 0.999 | 1,466 | 1,459 | 1,432 |

Our test uses 0.95 and waits for the loss to settle, so repair can win back only a few to about 20 steps of progress.
It could fail even if the idea is right. **Fix: add a beta2 = 0.999 arm**, where the repair has something to do.
Multiply L by the loss slope (nats per step) before any run; if that is below 0.0047, the test cannot see the repair.

## Finding 2: a spike can be caused without raising the learning rate [M, from K]
Adam's stability threshold is (2 + 2 beta1) / ((1 - beta1) eta) [K: 2207.14484]. Lowering beta1 lowers it:

| beta1 dropped from 0.9 to | threshold | same stability change as raising LR by |
|---|---|---|
| 0.8 | 18/eta | 2.1x |
| 0.5 | 6/eta | 6.3x |
| 0 | 2/eta | 19x |

The average step along a steady gradient does not change (m is an average). So a short **beta1 dip** should shake the
steep directions and leave steady progress alone. That removes the main objection to the LR kick, "you only used more
learning rate". Side effect: single-step noise grows, up to 4.4x at beta1 = 0.
**Main risk:** 2604.14108 reports, for SGD with momentum, a small-batch plateau of 2(1-beta)/eta. Converted to the
averaged form Adam uses, that is 2/eta, with no beta left [M]. If it carries over, the dip does nothing at small batch.
**Nearest work:** momentum gives larger catapults (2311.15051, fixed beta); 2604.14108 (fixed beta); 1-cycle style
schedules that lower momentum as LR rises. Not found: a beta1 dip used to trigger a catapult in Adam.

## Methods
1. **Beta1 dip (lead).** Set beta1 to b for W steps, then back to 0.9. Prediction: a spike appears where an LR kick of the
   matched size makes one. Kill: no response at b = 0 with W = 20, or no better than a matched LR kick.
2. **Dip, then climb.** A longer mild dip (b = 0.8) lets sharpness settle near 18/eta; back at 0.9 the model should
   tolerate about 2.1x the LR. A number fixed in advance. Rival: ordinary LR warmup. Kill: no more headroom than warmup.
3. **Aimed spike.** When sharpness bounces, gradients flip sign along the steep direction, so g_t - g_(t-1) points roughly
   along it at almost no cost. Push the weights only that way. Kill: no better than a random push of equal size. [S]
4. **Repair only when it pays.** Use L above: repair if L x slope exceeds a set value, otherwise leave v alone.
5. **Keep or undo.** Fork, spike, keep only if better on separate held-out data. Must be charged for the extra compute and
   compared with a no-spike run given the same compute. Selection itself is old (population-based training, 1711.09846).
6. **Harvest natural spikes.** Do not cause any; when one happens, keep the weights and repair only memory. v2's corrupted
   batch showed no useful gain at seed 0, so low priority.

**Order:** 1, then 2 if 1 works; 4 is free analysis. 3, 5 and 6 wait.
**Judgment odds:** a beta1 dip causes a usable spike, about 1 in 3; it beats plain warmup, about 1 in 6. Not calculated.

## Proposed change to the first test (needs Jasraj's yes)
- Add to stage 0: beta1 dips b in {0.5, 0}, W = 20, at both fork points, 200 steps: 800 steps, about 0.01 GPU-h.
- Run stage 1 a second time with beta2 = 0.999, its own priming: about 0.11 GPU-h.

## Not done
Close reading of the ten papers; kill searches for methods 2 to 4 ("1cycle", "momentum annealing", "oscillation
direction", "post-spike v recovery time"). The L formula needs a check against v2's logged runs.
