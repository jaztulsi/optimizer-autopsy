# Paired shrink and the baselines: CUDA 11M (Kaggle) and MI300X proxy, kept apart

*Written 2026-12-22 UTC. Exploratory: Spec 1 (`cycle_1_specs.md`) was written before these runs, but nothing here is
pre-registered under a tag.*

Damage is the validation loss at step 1999 minus the clean run (B\*), in nats, mean over seeds. Lower is better.
Planted dose c = 30, width 1, `corrupt_batch`.

**The two tables come from different hardware, model sizes and batch settings. Never average or pool them.**

## Table 1. CUDA, 11M model, Kaggle (7 seeds)

Batch 32 × grad_accum 2, two T4 GPUs. Evidence: [`results/kaggle_11m_2026-12-21/`](../../results/kaggle_11m_2026-12-21/)
(`kaggle_11m_results/summary.json`). Gate: noop, `lr_bump` and `corrupt_batch` forks Δ = 0, in-process and across processes.

| Arm | Spike at 1000 (7 seeds) | Spike at 1800 (7 seeds) |
|---|---|---|
| No repair | 0.0209 | 0.0217 |
| Undo v | 0.199 | 0.743 |
| Paired shrink | 0.0054 | 0.0049 |
| Undo m+v (oracle) | 0.0006 | 0.0000 |
| ZClip | 0.0201 | 0.0183 |
| SPAM | 0.0492 | 0.0225 |

## Table 2. MI300X (ROCm), proxy model, prereg-v3 (7 seeds)

Evidence: [`docs/prereg_v3_results.md`](../prereg_v3_results.md), "Effects" table, c = 30. Seeds 1 to 7.

| Arm | Spike at 1000 (7 seeds) | Spike at 1800 (7 seeds) |
|---|---|---|
| No repair (`Px30`) | 0.0213 | 0.0234 |
| Undo v | 0.193 | 0.703 |
| Paired shrink | not in prereg-v3 | not in prereg-v3 |
| Undo m+v (oracle) | 0.0007 | −0.0001 |
| ZClip | not run at c = 30 | not run at c = 30 |
| SPAM | not run at c = 30 | not run at c = 30 |

Paired shrink ran on the MI300X only as an exploratory follow-up (seeds 1 to 3, same cells): 0.003 to 0.012, against
0.021 to 0.034 for no repair (`docs/SUMMARY.md` §6; `results/mi300x_2026-12-19/extra/paired_shrink*`). prereg-v3 ran
ZClip and SPAM only at the real spike (c = 1, lag 3).

## What the CUDA run supports

- **Paired shrink: a derived repair, not the best one** (undo m+v ends lower, and ZClip ties it in A1). After an undo of v, scale m by s = min(1, √(v_after / v_before)). The scaling keeps the honest-Adam
  bound: if |m| ≤ C√v before, then s|m| ≤ C√v_after. The rescaling rule itself needs no gradient log, only a trusted v
  level; **in these runs the v level came from the RML undo log** (Spec 1 arm 4 uses arm 2's v edit), so the
  log-free version has not been tested. It removes about 75% of the no-repair damage at c = 30 (74% at step 1000, 77% at
  1800) and ends below no repair in 14 of 14 seed cells. Spec 1's verdict is **pass** (paired ≤ none + 0.005 in both
  cells).
- **Undo m+v is the oracle upper bound**, not a deployable method: it needs the clean gradient. It removes nearly all
  the damage.
- **Protective v is confirmed on CUDA.** Undoing v alone is about 9.5× worse than no repair at step 1000 (0.199 vs
  0.0209) and about 34× worse at step 1800 (0.743 vs 0.0217). Wiping v outright (`Bvreset`, A1 below) is far worse: 2.90 vs 0.027 for no repair
  with clipping off, and 0.62 vs about 0 in the clipped 3-step surge.
- **ZClip vs paired shrink: no general ranking.** At c = 30 paired shrink ends lower. In A1's unclipped one-step case
  ZClip ends slightly lower (0.0037, sd 0.0047, vs 0.0050, sd 0.0020; n = 5), within noise.
- **SPAM is worse than no repair at step 1000** at the planted dose c = 30 (`Px30|Bspam` against `Px30`; SPAM was not
  run at c = 1 in this batch): 0.0492 vs 0.0209, and close to it at 1800 (0.0225 vs 0.0217). This
  SPAM restarts its warmup clock at the fork (`start=inject_step`, the clock fixed in PR #43), so the old warmup bug
  does not explain it. SPAM ran with default settings; this is one setting on one model, not a verdict on SPAM.

## Regime map (A1, CUDA 11M, 5 seeds, damage 200 steps after the spike)

| Case | No repair | Wipe v (`Bvreset`) | Paired shrink | ZClip |
|---|---|---|---|---|
| One-step corrupt, clipping off | 0.027 | 2.90 | 0.0050 | 0.0037 |
| 3-step surge, clip 1.0 | −0.0001 | 0.62 | 0.0011 | −0.0001 |

- With clipping on, the 3-step surge heals by itself: no repair is needed and every repair is at best neutral.
- The damage that lasts comes from unclipped or large shocks (this row, and c = 30 in Table 1).
- Wiping v is harmful in both cases.

## Limits

- **Hardware and model.** Table 1 is CUDA on an 11M model at batch 32 × 2. Do not pool it with the MI300X or prereg-v3
  results, which use another model size, batch and GPU stack.
- **The 0.005 margin is a chosen threshold, not a noise test.**
- **The square-root ratio is not isolated.** A pass shows that shrinking m with v is enough to remove undo-v's harm. It
  does not show that √(v_after / v_before) is the reason; no other ratio was tried.
- **Synthetic spikes only.** All spikes are planted (`corrupt_batch`, c = 30, or the A1 cases). No natural spike was
  repaired.
- **Determinism** was checked per platform (Δ = 0 gates on CUDA and on the MI300X), never across platforms.
