# Research cycle 1: three ranked specs (revision 4)

Research agent, 2026-12-18, revised after the Tester's code checks and the Reviewer's review.
**Proposals only.** Nothing is approved or run. All three are exploratory, outside prereg-v3, and come after prereg-v3 and the RML block. Theory and sources:
[cycle_1_log.md](cycle_1_log.md).

Shared setup: proxy (3 layers, 6 heads, width 192, block 256), v2's data and config (batch 64, constant LR 3e-4, wd 0.1,
ε 1e-8, clip 1.0, betas (0.9, 0.95) unless stated, `max_steps` 2000 unless stated). Damage = held-out loss(arm) −
held-out loss(B\*), same slots. Horizons count from the inject step, as in `mve`: +h reads step inject + h − 1.
Cost uses about 95,000 proxy fork-steps per GPU-hour, trunk priming included.
Step counts assume `mve`'s unused default arms are switched off (`--taus= --c2-taus= --dts=` and unused placebos).
**Excluded run:** nonfinite loss in B\* or Pl_0, or Pl_0 ≠ B\* at any step. A diverged treatment arm is a failure, not an
exclusion. Verdicts use effect size, not p-values.

| Rank | Spec | Steps | GPU-h | Tag |
|---|---|---|---|---|
| 1 | Paired shrink kill test | 25,600 | 0.27 (one seed) | could make this paper |
| 2 | Sustained mild contamination | 15,000, then 27,000 (with an arm filter) | 0.16, then 0.28 | could make this paper if the pilot passes |
| 3 | Data-order ruler | 32,000 | 0.34 to 0.5 | could make this paper (limitations and ruler) |

---

## Spec 1. Paired shrink kill test

- **Hypothesis:** lowering v after a spike hurts because m is left too large for the new v; scaling m by √(v_after/v_before)
  removes that harm.
- **Why it matters:** it turns v2's largest repair failure with a targeted edit (undo-v is worse than doing nothing) into a
  tested mechanism.
- **Setup:** seed 0; planted spike at steps 1000 and 1800; c = 10 and 30; width 1; lag 0; fork to step 1999.
- **Arms**, per step and dose:
  1. none
  2. undo-v
  3. undo-m+v
  4. **paired:** exactly the v edit of arm 2, then m ← s·m with s = min(1, √(v_after/v_before))
  5. **undo-v + m projection:** arm 2, then |m| ≤ C√v_after with C = 1.165
- **Edge rules for arm 4:**
  - *v goes up.* dv is negative where the spiked gradient is smaller than the clean one, so undo-v raises v there. s is
    capped at 1: m is never amplified. The log's theory covers only coordinates where v falls.
  - *v_after = 0* (from the clamp in `undo`): s = 0, so m is cleared there. Keep it; a zero v with a nonzero m is the
    unsafe case.
  - *v_before = 0 and v_after > 0:* m unchanged.
  - *Both 0:* the v_after = 0 rule wins, so m is cleared. Test this case, since 0/0 gives NaN.
  - Report the fraction of coordinates in each case.
- **Controls:** B\* and Pl_0 once per step. B0 (the c = 1 spike) runs first, because it records G. Arms 1–3 should
  reproduce v2; if they do not, stop.
- **Measure:** damage at +20, +100, +200 and the end. Also log quantiles of s per tensor, and the norm of the weight
  update on the first repaired step, for arms 1, 2, 4 and 5.
- **Expected:** paired ≤ none, and far below undo-v. v2 at step 1999, c = 30: none 0.0154 and 0.0244, undo-v 0.2030 and
  0.5719 (steps 1000 and 1800).
- **Verdict step:** the end of the run, step 1999 (h = 1,000 from step 1000, h = 200 from step 1800). Other horizons are
  descriptive.
- **Pass:** in both c = 30 cells, paired ≤ none + 0.005. Report it as "within 0.005 nats of no repair", not "no worse".
- **Falsified:** in either c = 30 cell, paired removes less than half of (undo-v − none). Anything between is inconclusive.
- **Margin:** 0.005 nats is about the shuffled-order SD at step 1800 (0.0047). It is a chosen margin, not a noise test,
  and it is 20 to 33% of the damage with no repair.
- **Limit:** a pass shows that paired rescaling is enough to remove the harm. It does not show that the square-root ratio
  is the reason; another way of shrinking m might do as well.
- **Compute:** as `mve` is, about 19 forks × 1,200 steps plus 2,800 priming = 25,600, since P+, P−, U_m and the cooldown arm
  also run. An arm filter would cut this to about 18,400 (13 forks).
- **If it passes:** repeat on seeds 1–3 (about 0.8 GPU-h) before any claim.
- **Code needed:** two closures after `undo.undo(..., channels="v")`, the s and first-update logging, wiring into `mve`.
  CPU test: with ε = 0, m/√v is unchanged to rounding where v fell, and |m| never grows.
- **Priority: high.** Large known effect, one seed, and it can kill the lead idea in one run.

## Spec 2. Sustained mild contamination

- **Hypothesis:** at β2 = 0.999, many mildly bad steps in a row leave lasting damage beyond the loss of the good rows they
  replaced, where one such step does not.
- **Why it matters:** v2 found nothing to repair at a realistic dose. This looks for a realistic case, or closes the question.
- **Setup:** betas (0.9, 0.999); recipe `repeat_ngram` at its default frac 0.25 (a quarter of the rows replaced by
  repeated n-grams), not `corrupt_batch`, whose fully random tokens are not mild. Width W ∈ {1, 20, 100} from step 1000,
  `max_steps` 2000. No planted doses: at W > 1 they are stale away from B0's own path.
- **Junk seed:** set to the trunk seed. `mve` passes none today, so every trunk seed would get the same bad rows.
- **Horizons:** h = W + k reads k clean steps after the window. Use k = 1, 20, 100, 200, 500 and 900, set separately for
  each W, and compare widths only at equal k.
- **Masked arm:** in the window, the same rows that B0 replaces are dropped from the loss (targets −1, which the model's
  loss already ignores); the other 48 rows are unchanged. It loses the same real data as B0 and sees no junk.
- **Contamination damage** = held-out loss(arm) − held-out loss(masked). Every gate and verdict here uses it. Masked − B\*
  is reported separately, as the cost of the lost rows.
- **Pilot (seed 1, selection only):** B\*, Pl_0, masked and B0 for each W.
- **Gate:** B0's contamination damage at k = 900 is ≥ 0.01 nats at W = 20 or 100. If not, stop and report that. This is one
  seed at about twice the shuffled-order SD, so it only decides whether to go on.
- **If it passes:** the smallest passing W on fresh seeds 2–4. Arms: masked, and, applied at the first step after
  the window, none, undo-m+v, undo-v, paired (Spec 1's edge rules), m reset. Seed 1 never counts in the verdict. Spec 1 must have run
  first; drop the paired arm if it was falsified.
- **Undo target:** the gradient of the masked batch, not of the full clean batch that `undo.py` uses by default. The default
  would put the lost rows back into m and v, so a repair could score by restoring data.
- **What the controls mean:** masked is an oracle that drops exactly the bad rows. B\* is not a skip baseline: it trains on
  the real rows that a skip would lose.
- **Measure:** contamination damage at each k, masked − B\*, and quantiles of v/v̄ at window end, where v̄ is the masked
  arm's v at the same step.
- **Expected:** contamination damage grows with W. The frozen-gradient ceiling on stall is W·z²/2 steps.
- **Success:** at k = 900, undo-m+v or paired removes at least half of none's contamination damage in every included
  seed (minimum two), and that damage is ≥ 0.01 nats in each.
- **Falsified:** the gate fails at both W; or none's contamination damage on the fresh seeds averages below 0.01 nats; or it is all in
  the weights (undo-m+v removes less than 10% of it). Anything between is inconclusive.
- **Limits:** the weights also take W bad steps, which no state repair can undo. All seeds read the same real text from
  one start step, so the claim covers this stretch of text only.
- **Memory:** a per-step undo log is about 177 MB per step (two fp64 tensors per parameter), 17.7 GB per arm at W = 100.
  Keep one running decayed sum per undo arm instead: D ← b·D + (1−b)·delta each window step, then multiply by
  b^(at−1−last) at the undo. It works at any lag and equals the log in exact arithmetic, though not bit for bit.
- **Compute, with an arm filter that skips P+, P− and U_m:** pilot 3 × (1,000 + 4 × 1,000) = 15,000 steps. Repair stage
  8 forks × 1,000 + 1,000 priming = 9,000 per seed, 27,000 for three. Each recorded window step adds one
  forward/backward. The filter must also drop B0's record hook, or B0 still keeps its 17.7 GB log at W = 100.
- **Code needed:** the arm filter, a junk-seed argument through `mve`, the masked arm, the masked undo target (`as_record_hook` already
  takes a `clean_fn`), the running sum, the paired arm, wiring for m reset
  (`reset.as_pre_step(at, ("exp_avg",))` exists), and v/v̄ logging. CPU test: running sum against per-step log within a
  tolerance, at W ≥ 3 and lag > 0.
- **Priority: medium.** High value if it passes, but a null is quite possible.

## Spec 3. Data-order ruler

- **Hypothesis:** shuffled forks beat B\* because shuffling breaks up neighbouring text, not because of something special
  about the one stretch of text v2 used.
- **Why it matters:** it decides which noise ruler the paper may use, and whether v2's −0.033 nats is general.
- **Replication unit:** the stretch of text, not the seed. `get_batch` depends only on the step, so seeds change the
  starting weights and never the text.
- **Fresh evidence:** step 1800 is the stretch that suggested the hypothesis. Verdicts use only the three fresh stretches
  (600, 1000, 1400); 1800 is reported separately, as a replication on new trunk seeds.
- **Setup:** no spike; four stretches: fork at steps 600, 1000, 1400 and 1800, each with `max_steps` = fork step + 200, so
  only the next 200 slots are permuted (safe at constant LR). Trunk seeds 1 and 2.
- **Arms:** shuffle blocks of L consecutive steps, keeping the order inside a block: L = 1, 5 and 20, four forks each,
  plus B\* and Pl_0.
- **Order rule:** the order seed depends on trunk seed, fork step, L and fork number. Draws must be distinct, and at most
  a fifth of the neighbouring block pairs may stay neighbours in the same order (at most 1 of 9 at
  L = 20); redraw otherwise. L = 50 was dropped: 4 blocks give too few orders.
- **Measure:** mean held-out gap to B\* at +200 only, since earlier readings compare forks that have seen different
  batches. Also its SD per L, and the lag-1 correlation of step losses. Average the two trunk seeds within a stretch.
- **Expected:** a negative gap at L = 1 that shrinks as L grows, with the loss correlation returning.
- **Prediction written before any run:** most of the effect is already gone at L = 5, meaning its gap, averaged over the
  fresh stretches, is less than half of the L = 1 gap. Reason: in v2's files B\*'s step losses, trend removed, correlate
  0.64, 0.29 and 0.05 at lags 1, 2 and 3 from step 1000 (0.65, 0.31, 0.07 from 1800; computed by the Reviewer). This is
  reported beside the verdict and does not change it.
- **Pass:** the L = 1 gap is negative in all three fresh stretches, and the L = 20 gap, averaged over them, is less than
  half of the averaged L = 1 gap.
- **Falsified:** the L = 1 gap is zero or positive in two or more fresh stretches, or the averaged L = 1 gap is negative and
  the averaged L = 20 gap is at least 80% of it. Anything between is inconclusive.
- **Exclusion rule:** a stretch counts if at least one trunk seed is included; a verdict needs all three fresh stretches.
- **Limit:** four stretches of one dataset, read by one model. It supports a statement about this setup only,
  and about correlation of step losses, not of gradients.
- **Compute:** 14 forks × 200 steps × 4 stretches × 2 seeds = 22,400, plus 9,600 priming = 32,000. At v2's measured pace
  (about 10.4 s per 200-step data-order fork) allow up to 0.5 GPU-h.
- **Code needed:** a block-length argument on `probes.data_order`, with the order rule above; L in the branch
  names; and a `max_steps` flag on `mve` (or four config files).
- **Priority: medium.** It does not block prereg-v3, whose arms all share B\*'s order.

---

## Needed from others

- **Reviewer:** recheck Spec 2 only.
- **Tester:** confirm Spec 2's new counts, the masked arm and the undo target against the code.
- **Teacher:** put the specs to Jasraj only after both checks.
- **Coding:** nothing until a spec is approved.

## Changes from revision 1

- Spec 1: s capped at 1, zero-v rules, B0 and the extra `mve` arms counted, redundant 90% rule removed.
- Spec 2: milder recipe, memory estimate corrected from 9 to 17.7 GB per arm, horizons set per W, cost recounted.
- Spec 3: replicated over four stretches of text instead of three seeds, L = 50 dropped, only +200 read, cost recounted.

## Changes from revision 2

- Spec 1: rule for v_before = v_after = 0.
- Spec 2: junk seed follows the trunk seed, seed 1 only selects W, widths compared at equal k, running sum at any lag,
  code list added, arm filter lowers the cost.
- Spec 3: the order rule limits kept neighbours instead of blocks left in place; step 1800 no longer counts in the verdict.

## Changes from revision 3

- Spec 1: verdict step named; what a pass does and does not show.
- Spec 2: masked-rows control added, and damage is now measured against it; the undo targets the masked batch; the claim
  that B\* is a perfect skip is gone; cost 15,000 then 27,000 steps.
- Spec 3: the L = 5 prediction is written down; claims are about loss correlation only.
- Log, theory item 4: undoing m and v does not give the skipped-step state.
