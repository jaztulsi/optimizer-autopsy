# Spec: the log-free Paired Shrink decision (no GPU in this spec)

Jasraj, 22 Dec 2026: either narrow the log-free claim to Isochron Dating alone, or build a log-free v-target estimator
for paired shrink. Both options are written out here before one is chosen. Nothing here spends GPU time. Runner B
(124M) is not priced and the box is not requested until this is settled.

**Decision (Jasraj, 22 Dec): Option A's wording now; Option B's CPU code and tests next, as one PR. The Kaggle run waits
for a separate go-ahead.**

## The gap

Paired shrink edits m after v is changed: `m' = s·m`, `s = min(1, √(v_after / v_before))`
(`research/autopsy/paired_shrink.py`, `shrink`). Prop 4 (`research/theory/propositions.md`) proves that it keeps the
honest-Adam bound and is the unique closest such edit. The rule needs no log. Its **target**, `v_after`, does: in every
run so far, `v_after` came from the RML undo of v (`undo.undo(..., "v")`, Spec 1 arm 2). So the measured results are for
a repair that needs the log:

- Kaggle 11M, c = 30: it removes about 75% of the no-repair damage (74% at step 1000, 77% at 1800) and ends below no
  repair in 14 of 14 seed cells ([`kaggle_11m_results.md`](kaggle_11m_results.md)).
- Undo of m and v, which also needs the log, ends lower still. With the log, paired shrink is dominated.
- [`theory_reviewer_qa.md`](../theory_reviewer_qa.md) already says the log-free version is untested.

The one log-free method in the core stack is **Isochron Dating** (`research/localizer/isochron.py`; MI300X proxy, 4
seeds, T = 2.0 fixed before the run): median dating error 0.04 steps, 0 of 120 clean states dated, dated 30 of 54 at
c = 10, 51–52 of 54 at c = 30 and 54 of 54 at c = 100 in each pair of seeds, almost never at c = 3 (exploratory, first-pass,
[`MASTER_DISCOVERY_PLAN.md`](MASTER_DISCOVERY_PLAN.md)). It finds and dates a spike. It repairs nothing.

## Option A: narrow the claim to Isochron Dating

**What the paper says.**
- Log-free: Isochron Dating finds and dates a spike of c ≥ 10 from one checkpoint and a few fresh batches. A small spike
  (c ≤ 3) is not dated, which is where prereg-v2 and prereg-v3 found no lasting damage.
- Paired shrink: a lemma (Prop 4) and a mechanism check. Shrinking m with v removes undo-v's harm, which shows that v
  was holding m's echo back. It is presented as a log-based edit, not as a method to deploy. Undo of m and v is the
  better log-based repair.
- No log-free repair is claimed. The proxy head-to-head already retired shock-null as a repair
  ([`MASTER_DISCOVERY_PLAN.md`](MASTER_DISCOVERY_PLAN.md), A3).

**Edits (docs only):** the Prop 4 row of [`theory_results.md`](../theory_results.md) ("the proof holds; measured only
with a target from the log"), the paired-shrink bullet of `kaggle_11m_results.md` (already correct), `docs/SUMMARY.md`'s
"Exploratory (3 seeds)" line, and the paper's claims list.

**Cost:** no code, no GPU, about an hour of editing.

**Risks.** The paper has no answer for a run without a log. A reviewer can ask why paired shrink is in the paper if undo
of m and v beats it. The answer is that it is a lemma and a mechanism test, not a method. Isochron's numbers are one
proxy model, first-pass, and unchecked by a second reader. They need that check before the paper leans on them.

## Option B: build a log-free v target

**Pipeline, all from one checkpoint (m, v) plus a few fresh batches:**
1. Date with Isochron: `t̂ = isochron.date(m, v, g2, β1, β2)`. If it returns NaN (no datable spike), do nothing.
2. Estimate the clean v, `v̂`, by one of the two candidates below.
3. Apply paired shrink: `v' = v̂`, `m' = min(1, √(v̂/v))·m`, as `shrink(m, v, v̂)`. Weights are untouched.

**Candidate B1: shock-null target.** `v̂ = isochron.shock_null(m, v, t̂, β1, β2)`, which already exists.
- Needs no extra state and no extra gradients beyond the dating batches.
- It has a pole at the blind age, 8.4 steps at (0.9, 0.95), where a spike and healthy noise look the same. Rule: refuse
  if |t̂ − blind_age| < 2.
- It clamps at 0, and `shrink` clears m wherever v̂ = 0. If many coordinates clamp, B1 becomes an m reset, which the
  proxy head-to-head ranked poorly. Log the clamped fraction.
- On the proxy it removed 76–98% of the v error with the true age (A3). With the estimated age, it is untested.

**Candidate B2: fresh-batch target.** `v̂ = g2`, the per-coordinate mean squared gradient of K fresh batches at the
current weights. Isochron already takes g2 per coordinate, so B2 adds no new gradients.
- K = 20, about 1/(1−β2), so v̂ is about as noisy as v itself.
- It ignores m and the age, so it has no pole.
- Bias: the weights carry the spike's push, so g2 may read high. A high v̂ shrinks less, which errs toward doing
  nothing.
- **Data rule:** the fresh batches come from a fixed set of slots outside the training stream (for example
  `ref["val_slots"]`), never from the next training batches. Drawing them from the stream would shift the data cursor,
  the same confound that `B*` forbids.

**Out of scope:** a stored running average of v (v̄, `localizer/poison.py`) and a shadow bipower v (PLAN_V8, cheap predictor 4, J). Each
is a buffer kept during training, so neither is log-free in the sense that matters: the user did not save it.

**Code (CPU, no GPU):**
- `research/autopsy/paired_shrink.py`: a `target` argument (`"log"`, the current default; `"shock_null"`; `"fresh"`)
  in `repair`, with the refusal and clamp counts written to `stats`.
- `research/tests/test_paired_shrink_logfree.py`: plant a spike of known age and size in synthetic Adam states and
  check the following.
  - (i) B1 with the true age recovers the clean v within 5% away from the pole.
  - (ii) `t̂` error moves B1's v̂ by the amount the formula gives.
  - (iii) every target keeps `|m'| ≤ C√v'` when the input satisfies it.
  - (iv) a NaN date leaves the state bit for bit unchanged.
  - (v) the fresh batches never touch the training cursor (the `gstep` sequence of the fork is unchanged).
- About 150 lines, one PR, tested in CI.

**Run, once the code passes CI (Kaggle T4, free, Runner A's notebook; needs Jasraj's go-ahead per run; never pooled
with MI300X):**
- 11M, `corrupt_batch` at s = 1000, c = 10 and 30, 7 seeds.
- Arms: none, undo-v, paired (log target; reference, already measured), paired-B1 (t̂), paired-B1 (true age; separates
  dating error from target error), paired-B2, m+v reset, and undo m+v (oracle).
- Read at s + 300 and at the end of the schedule. The Pl_0 replay and the session gate apply as in the 2³ batch.
- First check on the CUDA trunks that T = 2.0 still gives no date on clean states. If it dates any, stop: Isochron
  needs its own threshold on this model.

**Pass rule, fixed before the run.** A target passes in a cell (dose) if:
- (a) its mean damage at s + 300 is at most 50% of no repair's;
- (b) it ends below no repair in at least 6 of 7 seeds;
- (c) it ends below the m+v reset, the other repair that needs neither a log nor an earlier checkpoint, by more than
  2σ_chaos with sign-flip p < 0.05.

Option B passes if one target passes in both cells. With two targets, Holm's correction at 0.05 applies to (c). It fails
if both targets miss in either cell. ZClip is reported for context only: it acts during the spike step, while this
repair acts afterwards on a saved checkpoint, so they do not compete for the same use.

**Prior art to check before any novelty claim:**
- the operation: C-DQN's `PopArt_rescale`;
- a one-time m projection: "Newer Is Not Always Better", arXiv 2612.11735;
- rebuilding state from row and column sums of v: HalfBit, arXiv 2612.00416, which
  [`cycle_1_log.md`](cycle_1_log.md) says to cite only if a log-free target is used.

The new part would be date-then-shrink from one checkpoint. A kill search is needed first.

**Cost:** about one CPU PR. The run is 8 arms × 2 doses × 7 seeds of an 11M fork on free Kaggle T4s, the size of the
2³ batch. No MI300X time.

**Risks.**
- The proxy already retired shock-null as a repair.
- B2's bias is untested.
- If B fails, the paper ends where Option A is, one PR and one Kaggle batch later.

## Recommendation (the choice is Jasraj's)

Take Option A's wording now, because it is true today and costs nothing. Write B's CPU code and tests as one PR. Then
run B on Kaggle only with Jasraj's go-ahead. If B passes its rule, the claim widens to "log-free repair of a dated
spike". If it fails, A stands and B is reported as a negative result. Either way, Runner B stays unpriced until the
choice is made.
