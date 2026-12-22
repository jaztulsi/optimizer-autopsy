# Baselines (section draft for the paper)

Draft by Edmund Eric Gah, 2026-12-22, for Eknoor to fold into the setup section and the appendix. Every setting below
is the one the prereg-v3 runs used (MI300X, seeds 1 to 7, `results/mi300x_2026-12-19/prereg_v3/`), read from the
result files' stamps and branch records, not from the code defaults. `{cite:key}` keys follow
`master-research/references.bib`, which now has every key used here.

---

## Text for §4 (Experimental setup)

**Baselines.** Each baseline is a branch of the same pre-spike snapshot at the injection step, so it replays the same
spike on the same data as "no repair" (B0) and differs from it only by its own intervention. Twelve comparators ran
at the realistic dose (c = 1, lag 3): skipping the spike batch with a tighter clip; one-time resets of m and v
together and of v alone; skipping the optimizer step, at the injection step and at the detector step; rollback and
skip in the style of PaLM {cite:chowdhery2022palm} and OPT {cite:zhang2022opt}, from a checkpoint at the injection step
and from one 20 steps earlier, at matched compute; SPAM {cite:huang2025spam} and its two halves (clipping only, reset
only); ZClip {cite:kumar2025zclip}; and AdaGC {cite:wang2026adagc}. SPAM, ZClip and AdaGC ran at their papers' default
settings and were not tuned. Table A1 lists every setting and the information each arm uses.

**Information.** Several baselines are given knowledge a trainer would not have: which batch was bad, or exactly when
the spike happened. We mark them *oracle* and never compare our repair against them as if they were deployable. The
detector-timed arms act at the step the detector fires, three steps after the spike window, the same information the
RML arms use. SPAM, ZClip and AdaGC run on every step and need no detector.

## Table A1 (appendix): the baselines as run

| Arm | What it does | Setting as run | Information used |
|---|---|---|---|
| Skip the batch, clip tighter (`Bs`) | Replaces the spike batch with the clean batch of the same data slot, and clips the global gradient norm at 0.5 | clip 0.5 (half the trunk's 1.0) | **oracle**: knows which batch was bad |
| Reset m and v (`Bg`) | Zeroes both moments once, right after the spike window; Adam's step counter is kept | at inject + 1 | **oracle**: knows when the spike ended |
| Reset v (`Bvreset`) | Zeroes v once, keeps m, at the same step | at inject + 1 | **oracle** timing |
| Skip the step, oracle (`Bskipstep`) | Runs forward and backward but skips the optimizer update; the batch is consumed, so the data stay aligned | the 1-step spike window | **oracle**: knows the spike step |
| Skip the step, detector (`Bskipstep_det`) | The same skip, starting at the detector step | inject + 3, for 1 step | detector |
| Rollback (`Brollback`) | Charged the 4 steps run before detection (L + 1, L = 3), restores the checkpoint at the injection step, and resumes on data it has not read | 996 steps after rollback from step 1,000; 196 from 1,800 | **oracle** placement: a checkpoint exactly at the spike |
| Rollback, k back (`Brollback_k`) | The same, from a checkpoint 20 steps before the injection; data resume on the first unread batch | k = 20; same charge; read 24 steps earlier in its own step count | detector, realistic checkpoint |
| SPAM (`Bspam`) | Clips gradient entries with g² > θ·v to the bound, resets m and v every ΔT steps, and ramps the update back up after each reset | θ = 5000, ΔT = 500, warmup 150, grace 20 | none (always on) |
| SPAM, clip only (`Bspam_clip`) | SPAM's clipping alone | ΔT = 0 (no reset, no warmup) | none |
| SPAM, reset only (`Bspam_reset`) | SPAM's reset and warmup alone | θ = 0 (no clipping) | none |
| ZClip (`Bzclip`) | Replaces global clipping: clips the gradient norm when its z-score against an EMA exceeds the threshold | α = 0.97, z = 2.5, adaptive scaling, cap 1.0, 25-step warmup | none |
| AdaGC (`Badagc`) | Replaces global clipping: clips each tensor against an EMA of its own gradient norm | ratio 1.04, β = 0.99, 100-step global-clip warmup at 1.0 | none |

Notes on Table A1:

1. **Rollback at matched compute.** Every branch gets the same number of forward and backward passes. The rollback
   arms are charged the L + 1 steps a trainer runs before it notices the spike, and train that many fewer steps after
   rolling back, so they end earlier in their own step count: 4 steps for `Brollback`, 4 + 20 for `Brollback_k`. Both
   change the order of the data, so neither is the clean counterfactual B*; they are compared on held-out loss only.
   The spike does not recur after rollback, which for `corrupt_batch` follows from the data skip.
2. **SPAM's clock.** SPAM's resets keep their place on the global step count (499, 999, 1,499, 1,999), so the fork
   from step 1,000 resets at 1,499 and 1,999 and the fork from step 1,800 at 1,999 only. Warmup and the clipping grace
   period follow only resets the fork itself ran: the trunk is plain AdamW, so a fork starts at full learning rate with
   clipping on. Because the run ends at step 1,999, every SPAM arm with resets takes its last update right after a
   reset, at 1% of the learning rate. Results are reported per injection step and never pooled, because where a spike
   falls relative to SPAM's resets changes what SPAM does to it.
3. **ZClip and AdaGC start warm.** Both keep running statistics of the gradient norm, and both warm up for longer than
   the time between a fork's start and the spike. Started cold, they would act as plain global clipping. Their
   statistics are therefore built by watching the trunk run up to the fork: each computes what it would have clipped
   and updates its statistics as if it had, without touching the trunk's gradients. The fork starts from those
   statistics.
4. **Implementation.** Every arm runs on the same `torch.optim.AdamW`. SPAM was written from the paper; its authors'
   code has no license and was used only to check behaviour. Its departures from the authors' version (torch AdamW's
   placement of ε, weight decay before the update, the warmup applied through the learning rate with weight decay
   rescaled so their product is unchanged, no sparse momentum) apply to every branch alike. ZClip and AdaGC follow the
   authors' Apache-2.0 code; on identical gradients with injected spikes, ours matched AdaGC's reference exactly and
   ZClip's to within 3×10⁻⁷ relative.
5. **Determinism.** The rollback pieces were checked on the MI300X before the runs: both rollback arms matched an
   independent rebuild and a rerun of themselves, and a data offset under 40-step gradient accumulation matched training
   at the shifted step, all bitwise (max |Δ| = 0), as did the cross-process fork gate
   (`results/mi300x_2026-11-10/2026-11-10_stages/stage3/`). The update-skip flag used by the skip-step arms is covered by
   CPU tests only.
6. **Not in the prereg-v3 battery.** `Bvbar` (v reset to its pre-spike average) and the band-clamp baseline need v̄,
   which the prereg-v3 runs did not record. The band clamp ran only in the exploratory `mve --c3` runs (seeds 1 to 3,
   `results/mi300x_2026-12-19/extra/c3cwb_*`), reported with the repair operator.

## Figures in this section, checked against the result files

Recomputed from the raw result files with a script that shares no code with the project's scorer:

- **Remedy table** (`docs/prereg_v3_results.md`, 17 arms × 2 injection steps): all 34 means and all 34 "helped in n of
  7 seeds" counts match, read at the end of the run (step 1,999).
- **P5(a)** (clearing v does harm): all 7 per-seed values (+0.192 to +0.209) and the mean of +0.148 match.
- **S3** (SPAM's cost comes from its reset): +0.0231, positive in 7 of 7 seeds, matches **at step 1,998**. At step
  1,999, the step the remedy table uses, it is +0.0259, also positive in 7 of 7 seeds.
- **Kaggle 11M note** (`docs/research/kaggle_11m_results.md`): the A1 regime map (no repair, `Bvreset`, ZClip, both
  cases, 5 seeds) and the SPAM comparison (0.0492 against 0.0209 at step 1,000; 0.0225 against 0.0217 at 1,800) match.

## Open items (resolved 2026-12-22)

1. `references.bib` now has `chowdhery2022palm` (PaLM, JMLR 2023, arXiv 2204.02311) and `zhang2022opt` (OPT, arXiv
   2205.01068).
2. `docs/prereg_v3_results.md` now names its steps: S3 is read at step 1,998 (horizon 999), with +0.0259 at 1,999; the
   repair battery is read at step 1,999, and its note says the SPAM rows there include the last-step reset (+0.0292 at
   1,999, +0.0265 at 1,998).
3. `docs/research/kaggle_11m_results.md` now says its SPAM comparison is at the planted dose c = 30 (`Px30|Bspam`
   against `Px30`), and that SPAM was not run at c = 1 in that batch.
