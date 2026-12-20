# Research cycle 1: log and novelty check

Research agent, 2026-12-18. Nothing was run. Numbers come from committed v2 JSON (seed 0) or hand derivation.
Labels: **[known]**, **[likely]**, **[speculative]**. Specs are in [cycle_1_specs.md](cycle_1_specs.md).

## 1. Short version

- No paper was found that already does RML or C3, and nothing here changes prereg-v3. The search has limits (§6).
- Lead idea: **paired shrink**. When an inflated v is lowered, lower m by the matching square root. The arithmetic is
  not new (§4). Using it to repair a spike was not found.
- The v2 data-order result has a likely cause: the training text is read in order, so neighbouring batches are alike (§2).
- Must cite before the 14 January abstract: arXiv 2612.11735, the paper PLAN_V8 lists as P0oFJZXAh8 (§5).

## 2. Data-order forks: why all ten ended below B\*

`get_batch` (`research/data/prepare.py:137`) reads one contiguous span per step and never shuffles. `data_order`
permutes single steps, so it changes two things: the order, and how alike neighbouring batches are.

| From `results/mi300x_2026-11-10/2026-11-10_stages/dord_inj1800/` | B\* (text order) | 10 shuffled forks |
|---|---|---|
| Lag-1 correlation of per-step training loss | 0.67 | −0.16 to 0.15 |
| Mean training loss over the same 200 batches | 2.804 | 2.778 to 2.787 |
| Mean training loss, last 20 steps | 2.567 | 2.699 to 2.808 |

Mean held-out gap (fork − B\*) at steps 1800, 1819, 1899, 1999: +0.0016, −0.0147, −0.0281, −0.0331 nats.

- **[known]** The stream is correlated and the shuffle removes that. The gap is absent after one step and then grows.
- **[likely]** Correlated batches carry less fresh information per step, which costs loss. Hu et al.,
  [2209.07446](https://arxiv.org/abs/2209.07446) (preprint, abstract read), rank SGD input sequences: those that are
  more efficient for MCMC give smaller asymptotic error. That is asymptotic SGD theory, so it supports the direction only.
- **Not shown:** that correlation *causes* the gap. One stretch of text, one seed. Seeds alone cannot fix that,
  since `get_batch` gives every seed the same text. Spec 3 uses four stretches.
- **For the paper:** B\* is not an unlucky draw from the shuffled orders; it is a different kind of order. Arms that share
  B\*'s order are unaffected, so prereg-v3 stands. The 0.0047 SD is the spread among *shuffled* orders, and should not be
  presented as the spread among orders like the trunk's. State in the paper that the trunk does not shuffle.

**Tester's recovery-time confound.** v2 already holds a partial answer: Bvreset − B\* at matched time after the spike.

| Steps after the spike | +19 | +99 | +199 | +999 |
|---|---|---|---|---|
| Spike at 1000 | 1.447 | 0.369 | 0.211 | 0.053 |
| Spike at 1800 | 5.268 | 2.294 | 1.598 | n/a |

At equal recovery time, clearing v late is still 3.6 to 7.6 times worse. Recovery length alone does not explain it.
One seed, one phase pair.

## 3. Paired shrink: theory

**Move.** Per coordinate, with v the current value and v' ≤ v the repaired one, set s = √(v'/v), then m ← s·m, v ← v'.
Where the edit would raise v, leave m alone (s is capped at 1). Adam's step counter is untouched. Ignoring ε, m/√v does not change, so the repair moves no weight by itself.

**Assumptions.** Per-coordinate frozen-gradient model: v̄ is steady, the spike adds ε1·G to m and ε2·G² to v
(ε1 = 1−β1, ε2 = 1−β2), z = |G|/√v̄, x = ε2·z², bias correction finished, ε ignored, no feedback from w to g.

1. **Less echo than doing nothing [derived].** Repair at lag τ to v' = v̄. At j steps later the echo is
   ε1·z·β1^(τ+j)/√(1+xβ2^τ). Doing nothing gives the same numerator over √(1+xβ2^(τ+j)), which is smaller. So the paired
   echo is never larger, at any lag or dose.
2. **No more stall than doing nothing, if β2 ≥ β1 [derived].** For a constant honest gradient the claim reduces to
   1−u(β2^j·X) ≥ β1^j·(1−u(X)), with u(X) = 1/√(1+X) and X = xβ2^τ. 1−u is concave and zero at 0, so the left side is at
   least β2^j·(1−u(X)), and β2 ≥ β1 finishes it. This covers the loss of honest momentum that s also causes.
3. **Worst-case total echo, τ = 0 [derived].** In units of the learning rate:

| Move | Bound | (0.9, 0.95) | (0.9, 0.999) |
|---|---|---|---|
| Nothing | ε1/(√ε2·(1−β1/√β2)) | 5.84 | 31.8 |
| Paired shrink | 1/√ε2 | 4.47 | 31.6 |
| Undo v only | z | no bound | no bound |
| Undo v, then clip \|m\| to C√v | C/ε1 | 11.7 | 72.7 |

So paired shrink mainly removes the stall; its echo saving is at most about 23% at β2 = 0.95 and almost nothing at 0.999.

4. **It does not beat full undo or skip.** Undoing m and v gives the moments the clean gradient would have left, with
   no echo and no stall, but the weights keep the spike's own update. So it is not the skipped-step state. Paired shrink needs less information: a trusted v level, no gradient log. That is its only advantage.
5. **Limit on realistic damage [derived].** One bad step costs at most z²/2 effective steps of stall, for every β2,
   since 1−1/√(1+X) ≤ X/2. W bad steps cost at most W·z²/2. At z = 3 one step costs at most 4.5. With W = 100 and z = 3 the
   stall after the window is about 333 steps at β2 = 0.999 and 29 at 0.95. If repair ever matters at a realistic dose,
   it should be under sustained contamination with a long v memory. **[speculative]**

**What could break it.** v̄ out of date because curvature rose; rare-token rows where v̄ is tiny; ε; feedback from w to g.
The m-plus-v additive split already failed in v2, so the bounds above are guides, not forecasts of loss.

**Conflicting evidence.** The [Marin 32B retrospective](https://marin.readthedocs.io/en/latest/reports/marin-32b-retro/)
(project report) rebuilt optimizer state offline, held for a few thousand steps, then relapsed; QK-Norm fixed it.
At c = 1 v2 found no lasting damage, so there may be nothing to repair at realistic single-step doses.

## 4. Novelty check

| Idea | Closest prior work | Difference | Verdict | Tag |
|---|---|---|---|---|
| **Paired shrink** as spike repair | (a) Optimizer code for Wang & Ueda's C-DQN paper ([2106.15419](https://arxiv.org/abs/2106.15419)), [secB.5/optimizers.py:105-107](https://github.com/Z-T-WANG/ConvergentDQN/blob/bd3468dc4ceb9581f6935e5268e17108bd5db992/secB.5/optimizers.py#L105-L107): m×`rescaling`, v×`rescaling²`, named `PopArt_rescale`. (b) [2612.11735](https://arxiv.org/abs/2612.11735): keeps v, clips m to a history bound, for checkpoint recovery | (a) One factor per tensor, for a change of output scale, no spike; default is 1 and I found no caller that sets it in the files I read. (b) Never lowers v | **Operation TAKEN. Use as spike repair: not found** | could make this paper (as a mechanism test) |
| Why lowering v alone hurts, predicted from the m/√v mismatch | 2612.11735 shows new m with old v costs 2.54 nats on average, against 0.0053 for the matched old pair | Theirs is checkpoint mixing; ours is a spike, with a dose and a lag | Mechanism TAKEN, setting open | could make this paper |
| Envelope check \|m\| ≤ C√v as a corruption alarm | Same bound: Patitucci & Mokhtari (PLAN_V8) and 2612.11735 | A spiked but honestly computed state always satisfies it, so it cannot detect spikes; bit flips only | Bound TAKEN | next paper |
| Same shrink for Muon, Lion or sign momentum | Musec ([2609.11655](https://arxiv.org/abs/2609.11655), abstract read) clips Muon's momentum spectrum every step | One-time, after a detected spike | PARTIAL | next paper |
| Sustained contamination as the regime where repair matters | Kim ([2608.15824](https://arxiv.org/abs/2608.15824), PLAN_V8 ledger): a rare large gradient keeps v high for about 1/(1−β2) steps | The W·z²/2 ceiling and a causal test | PARTIAL | could make this paper, if the pilot passes |

Do not write "first to rescale m and v together".

## 5. Rivals to cite or answer before 14 January

1. **[2612.11735](https://arxiv.org/abs/2612.11735), "Newer Is Not Always Better"** (preprint; parts of the full text
   read). PLAN_V8 still cites it as P0oFJZXAh8. Beyond the keep-v result, it has a one-time m projection that cuts gaps of
   19.41 and 24.32 to 0.0074 and 0.0096, and a one-time m reset that ends slightly below its reference. **Answer needed:**
   our undo-v result fits their mechanism, so the paper's new part must be the spike, the dose, the lag and the fork control.
2. **[2609.35392](https://arxiv.org/abs/2609.35392), Hidden Ratio** (preprint; passages read; arXiv version of GZha6judfp).
   It gives a worked spike example where the m–v ratio leaves its usual range unless β1 = β2. Cite beside the β1 arms.
3. **[2612.00416](https://arxiv.org/abs/2612.00416), HalfBit** (preprint). Rebuilds lost state from row and column sums of
   v. Cite only if a log-free target is used.
4. **[2604.00726](https://arxiv.org/abs/2604.00726)** (preprint, abstract only). Detects a harmful update and redoes the
   step. Cite under skip and rollback.
5. **Skip-step practice:** [OLMo-core](https://github.com/allenai/Olmo-core/blob/adeccd3654097d6b8541f65fce5de53b68551c95/src/olmo_core/optim/skip_step_optimizer.py)
   (code read): 6σ on loss or gradient norm over 128 steps; m, v and the step counter are left alone.

## 6. What was searched, and limits

- arXiv API, web search, GitHub code search, PLAN_V8, `docs/novelty/` and `master-research/`.
- Most papers were read as abstracts. 2612.11735 and 2609.35392 were read in part. GitHub code search was rate-limited and
  did not cover NeMo. "Not found" is weak evidence.
- No published explanation specific to contiguous-text order in small language-model runs was found.

## 7. Open questions

1. Does undo-v's harm vanish once m has forgotten the spike (lag of 50 or more)? The model says it should fall like β1^τ.
2. Does any sustained dose at c = 1 leave damage above noise? If not, repair is a mechanism result, not a remedy.
3. What is the right noise ruler for a trunk trained on unshuffled text?
