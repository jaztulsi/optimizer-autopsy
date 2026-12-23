# Spec: module-level 2³ moment factorial (Prop 5), 11M on Kaggle T4

*Written 2026-12-22 UTC by the Research Agent. Design decisions are Jasraj's (22 Dec): factors, levels, τ = 0, the
300-step outcome, the T4 platform. This spec is fixed before any run; anything added later is labelled exploratory.*

**Question.** After a planted spike, which group of optimizer moments carries the damage that lasts: attention QKV, MLP
or LayerNorm? And do the groups add up, or interact?

**Theory.** Prop 5 in [`research/theory/propositions.md`](../../research/theory/propositions.md): with a deterministic
fork, each of the 8 hybrid outcomes is identified by one run, and the Shapley shares sum to Y(111) − Y(000).

## Design

| Item | Value |
|---|---|
| Platform | Kaggle, 2 × T4 (CUDA). The Δ = 0 gate passed there for Runner A: noop, `lr_bump` and `corrupt_batch` forks, in-process and across processes ([`kaggle_11m_results.md:14`](kaggle_11m_results.md)). It runs again at the start of every session of this batch, and each job is tagged with its gate; a nonzero Δ stops the batch. The analysis scores a seed only if its job carries a PASS gate tag. |
| Model and trunk | Runner A's 11M config: prereg-v3's `t1_pilot/config.yaml`, batch 32 × grad_accum 2, clip off, `max_steps` 2000 (the LR schedule must match Runner A's, so `max_steps` is not shortened). |
| Spike | `corrupt_batch`, c = 30, width 1, at step s = 1000. (s = 1800 is out: 300 steps after it pass the end of the schedule.) |
| Seeds | 1 to 7, as Runner A. |
| Groups (names from `model/nanogpt.py`) | QKV = `attn.c_attn`; MLP = `mlp.c_fc`, `mlp.c_proj`; LN = `ln_1`, `ln_2`, `ln_f`. A bias goes with its module. |
| Held at B0 in every arm | the weights w; the moments of `wte` (tied with `lm_head`, counted once), `wpe` and `attn.c_proj`; data slots, RNG, LR. |
| Lag | **τ = 0**: the swap fires at the top of step s + 1, the slot of `U_mv@0` (`undo.undo_step(s, 0)`). |
| Arm a = (a_QKV, a_MLP, a_LN) | a_g = 1: group g keeps B0's (m, v). a_g = 0: group g gets the clean moments, made by the RML undo of m and v (`undo.undo(..., channels="mv")`) restricted to that group's parameter names. At τ = 0 that undo gives B\*'s moments up to rounding. |
| Arms per seed | the 8 hybrids; Y(111) is `Px30` (no repair). Also `B*`, the full `Px30|U_mv@0` (all groups, as Runner A), and 4 ulp placebos `Pl_w#0..3` for the chaos floor. mve also runs `B0` (it records the planted gradient the undo needs) and `Pl_0` (the replay check: it must equal `B*`), so each seed runs 16 forks. |
| Outcome Y(a) | held-out (validation) loss at horizon s + 300 = 1300, minus `B*` at the same horizon. As everywhere in mve, horizon h is probed after step s + h − 1 (here after step 1299, the 300th update counting the spike), the convention behind prereg's "step 1999". Secondary, not scored: horizons s + 20 and s + 100. |

**Not run unless the T4 budget allows:** τ = 3 as a robustness arm (8 more hybrids per seed). τ = k\* (8.4 at
(0.9, 0.95)) is never the primary lag: by then the moments are healthy again (Prop 2), so a swap moves nothing.

## Analysis (fixed now)

Per seed, from the 8 values Y(a):
- main effect of g: mean of Y over a_g = 1 minus mean over a_g = 0;
- two-way and three-way interactions: the usual ±1 contrasts of the 2³ design;
- Shapley shares φ_QKV, φ_MLP, φ_LN (Prop 5 weights 1/3, 1/6, 1/3); check they sum to Y(111) − Y(000);
- outside share: Y(000) − Y(`Px30|U_mv@0`), the damage still held by `wte`, `wpe` and `attn.c_proj`.

Across the 7 seeds: report the median and the per-seed values, and a 95% BCa interval for the mean
(`analysis.stats.paired_bootstrap`). An effect counts as real only if its mean exceeds twice the placebo SD (σ from
`prereg_v3.floor`) and the exact one-sided sign-flip test gives p < 0.05 (`analysis.stats.sign_flip_p`, applied to the
effect for a positive effect and to its negative for a negative one; the smallest p with 7 seeds is 1/128). No other
test is scored.

**Reading.** One group with a real main effect and the others under the floor: that group carries the echo. Several
real main effects with small interactions: damage adds across groups. A real interaction: the groups are coupled, and
the w/m/v-per-module variant (24 arms) becomes worth asking for. Only if one main effect is strong.

## Limits stated now
- One spike type (planted, c = 30), one step, one model size. These are CUDA T4 numbers: never pooled with MI300X
  results.
- The split is between groups of moments (m and v together). It does not separate m-echo from v-stall.
- Each Y(a) is exact under determinism, but a contrast can still be chaos-sized: hence the placebo floor.

## Ride-along tests (Jasraj, 22 Dec; fixed now, secondary, not part of the 2³ scoring)
Same 7 seeds, same trunks, same session gate rule.

**(a) Direct ceiling test (Prop 3).** On each seed's trunk at s = 1000, run X4's none arm only:
`mve --battery echo --echo-arms none --echo-z 30,300,3000,30000 --echo-steps 60` (x = (1−β2)z² = 45 to 4.5×10⁷;
z = 30 repeats the MI300X X4 dose). The plant gives every entry of the target tensor the same dose, so the logged
echo (d− − d+)/2 is the mean displacement of coordinates at one x. The ceiling for that fork is
D_eff = `damage_law.echo(1e9, lrs=lrs)`, the z → ∞ limit with the fork's logged step sizes (D = 5.84 per unit step).
- **Holds** if, in every gated seed, every echo is ≤ 1.05 D_eff and every echo at z ≥ 300 is ≥ 0.90 D_eff.
- **Broken** if any echo exceeds 1.10 D_eff.
- Otherwise, neither. Also reported: the echo / D_eff ratio for each seed and z.

**(b) Blind-step baseline (Prop 2).** In the battery's `B0` and `B*` forks, log Σm²/Σv over all parameters after each
step for ages 0 to 59 (the `on_step` code of `autopsy/head_to_head.py`, lines 121 to 125). Observed k = the first age
t ≥ 1 at which B0's ratio is below B\*'s (that file's line 149). Predicted k\* = ln(ρ0² / R0) / ln(β1²/β2), with ρ0² = B\*'s
ratio at age 0 and R0 = (1−β1)²/(1−β2) = 0.2; also the κ value, 8.4.
- A seed is testable only if B0's ratio at age 0 is ≥ 0.8 R0 (the spike dominates both sums); report how many are.
- **The exact-value claim is rescued** only if |k − k\*| ≤ 1 in at least 6 of the 7 gated seeds and the mean |k − k\*|
  is below the mean |k − 8.4|. Otherwise Prop 2 stays invariance-only. One dose (c = 30), so invariance is not tested
  here.
- Expected: no. On the MI300X proxy (one seed), ρ0 gave 10.1 and 10.3 against 13 and 9
  ([`docs/theory_results.md`](../theory_results.md)). These are CUDA T4 numbers: never pooled with that.

## Build needed (Coding)
- `undo.undo` takes an optional set of parameter names (default: all, so existing arms do not change).
- An `mve` battery `module2x3` that emits the 8 hybrid arms plus the arms above, at τ = 0 (τ = 3 behind a flag).
- A Kaggle runner entry like Runner A's A2 jobs, horizons `20,100,300`.
- A CPU test: with every group at 0, the hybrid equals `Px30|U_mv@0` on those groups' moments.
- Ride-along (a): an `--echo-arms` option for `mve --battery echo` (default: all five arms), so the T4 run plants only
  the none arm. The other arms are left out on purpose: undo_v at z = 30,000 would move each entry by about z × lr.
- Ride-along (b): the battery records B0's and B*'s Σm²/Σv for ages 0 to 59 in its JSON.

## Cost [estimate]
Runner A's A2 job (trunk to 1000, then 13 arms run 1000 steps each) took 7,540 to 9,250 s per seed on one T4
(`results/kaggle_11m_2026-12-21/kaggle_11m_results/done/`). This batch has 16 forks run 300 steps each, so about 0.5 to
1 h per seed [estimate], about 2 to 4 h wall clock for 7 seeds on 2 T4s [estimate]. Ride-along (a) adds 8 forks of 60
steps per seed (480 fork-steps against the battery's 4,800), about 10% more [estimate]; (b) adds only logging.
Kaggle's free GPU quota is not MI300X budget.
