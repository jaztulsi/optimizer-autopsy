# Theory results note

The five propositions are in [`research/theory/propositions.md`](../research/theory/propositions.md). This note says
what has and has not been run.

| Item | State |
|---|---|
| Kernel scoring on the prereg-v3 dose arms (`research/theory/fit_kernel.py`) | run 22 Dec on a Kaggle CPU kernel from commit b0bcb4f; fails the frozen rule, but the test averaged the dose, so it is **inconclusive** (below) |
| CPU tests (`research/tests/test_fit_kernel.py`) | pass in CI (PR #72) |
| R-F2's frozen check against torch AdamW (`research/tests/test_coupling.py`) | on main since PR #37; passes in CI |
| Module-level 2³ factorial (Prop 5) | run 22 Dec on Kaggle T4 (CUDA), 7 seeds, scored in CI (PR #80): **tested and supported**; MLP 71.5%, QKV 21%, LN 7.5% of the groups' share; 28% of the removed damage sits outside the three groups (below) |
| Blind step from the logged pre-spike level (Prop 2) | three attempts (κ, ρ0, the 2³ ride-along): **untestable**; Prop 2 stays invariance-only and no further attempts are made (Jasraj, 22 Dec; below) |
| Direct ceiling test (Prop 3) | run as a ride-along of the 2³ batch (CUDA T4, 7 seeds, z = 30 to 30000): **holds** in 7 of 7, echo / D_eff 0.970 to 0.999 (below) |
| Proof and prior-art review (Research Agent, 22 Dec) | done; the proofs hold, wording fixes applied |
| Coarse-dose kernel on the logged quantiles (`research/theory/coarse_dose_kernel.py`) | run in CI (PR #77): removes the π ≈ 1 saturation but under-predicts measured π in 63 of 64 seed-cells; L-a 5 of 16 (below) |
| Distribution of π(x_i) against measured π (`research/theory/distribution_kernel.py`) | run in CI: measured π inside the predicted IQR in 61 of 64 seed-cells, a weak check (below) |
| Triage from free stats (`research/theory/triage_from_stats.py`) | run in CI: **negative** on the 2σ_chaos label; at 0.01 nats beats the majority rule only by splitting on dose size (below) |
| Kernel-fix research (`research/theory/kernel_fix.py`, `kernel_novel.py`; PR #78) | run in CI: no zero-parameter correction or bracket rescues the aggregate; **Prop 1 is placed as a per-coordinate lemma** (Jasraj approved, 22 Dec; below) |
| Prior-art positioning (Gao, Bai, Xu) | [`docs/theory/prior_art_positioning.md`](theory/prior_art_positioning.md) |

## Paper framing (Jasraj, 22 Dec)

| Prop | What the paper may say | Evidence |
|---|---|---|
| 1. Spike kernel (R-F2) | A per-coordinate lemma: the kernel gives each coordinate's displacement and protection share π(x). No aggregate loss-level claim | X4 matched the per-coordinate displacement within 2.2% (none and undo-v arms). The aggregate needs a curvature weight that the logs do not identify, and no zero-parameter method recovers it (kernel-fix research, below) |
| 2. Blind step | Invariance only: the crossing does not move with spike size (one seed). The exact step is untestable after three attempts; no further attempts | Proxy, MI300X, seed 1337: crossing at 13 (spike at 1000) and 9 (spike at 1800), the same at c = 10 and c = 100. No formula predicts the exact step (below). The 2³ ride-along (CUDA T4) was testable in 0 of 7 seeds |
| 3. Ceiling | Directly confirmed, 7/7 seeds, echo / D_eff 0.970 to 0.999 | CUDA T4 (11M, planted c = 30 trunk, s = 1000), X4's none arm at z = 30, 300, 3000 and 30000: every ratio ≤ 1.05 and every ratio at z ≥ 300 ≥ 0.90 (below). The MI300X X4 reading (0.97 at z = 30) stays separate |
| 4. Paired shrink | The proof holds. A lemma and a mechanism check, presented as a log-based edit, not a method to deploy; undo of m and v is the better log-based repair | Measured only with a v target from the RML undo log (Kaggle 11M, c = 30: about 75% of the no-repair damage removed, below no repair in 14 of 14 seed cells). The operation m' = m√(v'/v) pre-exists (C-DQN's `PopArt_rescale`); the novelty is its use as a spike repair |
| 5. Module 2³ | Tested and supported | Kaggle T4 (CUDA), 7 seeds, τ = 0: each hybrid identified by one run (placebo floor 1.3×10⁻⁷ nats), Shapley shares sum to Y(111) − Y(000); three real main effects, small interactions (below) |

**The intro must not claim that the blind step lands at 8 to 13.** It may say the ceiling was confirmed directly, on CUDA T4 at one model size and one spike step.

**No log-free repair is claimed (Jasraj, 22 Dec: Option A of [`spec_logfree_paired_shrink.md`](research/spec_logfree_paired_shrink.md)).** The log-free result is Isochron Dating alone: it finds and dates a spike of c ≥ 10 from one checkpoint and a few fresh batches (MI300X proxy, 4 seeds, first-pass; it needs a second reader before the paper leans on it). It repairs nothing. A log-free v target for paired shrink (Option B) is being built as CPU code; the claim widens only if it passes the pass rule fixed in the spec.

## Prop 2: does the pre-spike level set the blind step?
The blind step is where the spiked run's Σm²/Σv first falls below the clean twin's (`autopsy/head_to_head.py`, line
149). Prop 2 puts the healthy level at κ = (1−β1)/(1+β1) = 0.0526 and predicts 8.4. With the measured healthy level
ρ0² in place of κ, `k* = ln(ρ0²/R0) / ln(β1²/β2)`, with R0 = (1−β1)²/(1−β2) = 0.2 (Jasraj's ρ0 form, squared). Both
head-to-head files log Σm²/Σv at every step for every arm (`results/mi300x_2026-12-19/extra/h2h_inj1000/h2h_s1337.json`,
`h2h_inj1800/h2h.json`; proxy config, seed 1337, MI300X; gate 0.0 in both).

| Spike at | ρ0² (B\* at age 0) | k* from ρ0 | k* from κ | Observed, c = 10 and c = 100 |
|---|---|---|---|---|
| 1000 | 0.0398 | 10.1 | 8.4 | 13 |
| 1800 | 0.0390 | 10.3 | 8.4 | 9 |

**No.** The two pre-spike levels are almost equal, so they predict almost the same step and cannot give a split of 4.
ρ0 does move the mean prediction from 8.4 to 10.2, nearer the observed mean of 11. **Only the invariance stands.**

Where the split comes from: the clean twin's level drifts after the spike. At 1000 it falls from 0.040 at age 0 to 0.028
and 0.027 at ages 12 and 13; at 1800 it rises to 0.054 at age 9. Its mean over ages 0 to 19 (0.032 and 0.041) gives 11.5 and 9.9,
the right order but a gap of 1.6, not 4. The clean level also jumps between single steps (0.041 to 0.054 between ages 8
and 9 at 1800), so a crossing carries about ±1 step of noise. A predictor that uses the clean curve after the spike is
not a prediction, since that curve defines the crossing.

What does hold exactly: at c = 100 the spiked run's Σm²/Σv equals R0 (β1²/β2)^age = 0.2 × 0.8526^age to within 0.001
for ages 0 to 19 at both steps (0.1996 at age 0, 0.0900 at 5, 0.0407 at 10, 0.0184 at 15). That is Adam's EMA
arithmetic on a gradient that dominates both sums, not a new result.

`MASTER_DISCOVERY_PLAN.md` also says "step 11 at c = 10 and step 9 at c = 100". That does not match these two files
(13 and 9, each the same at both c); its source is not recorded.

**Closed: untestable after three attempts (Jasraj, 22 Dec).** (1) The κ form predicts 8.4 against 13 and 9. (2) The
measured ρ0 form predicts 10.1 and 10.3 against 13 and 9 (both on the MI300X proxy, above). (3) The 2³ batch's
ride-along (CUDA T4, 7 seeds, c = 30 at s = 1000; section below) was testable in 0 of 7 seeds: B0's Σm²/Σv at age 0
was under 0.8 R0 in every seed, so the spike does not dominate both sums there, and the crossing came at age 1 in six
seeds and 6 in one, against k* = 9.75 to 11.2. Prop 2 stays invariance-only, and no further attempts are made.

## Prop 3: how close the X4 echo came to the ceiling
X4's none arm (`results/mi300x_2026-12-19/rml/x4_inj*/`, seed 1, constant step size 3×10⁻⁴ over 60 steps) measured the
echo at z = 2, 6, 10 and 30 within 2.2% of Ψ(z) at both steps. The ceiling with these step sizes is
D_eff = Σ_k lr_k (1−β1) r^k / √(1−β2) = 3×10⁻⁴ × 5.79 = 1.74×10⁻³ over 60 steps. At z = 30 (x = 45) the echo is
1.685×10⁻³ and 1.682×10⁻³, 0.97 of D_eff, below it. That is one dose below saturation, read with X4's ±20% rule; it
does not test that no dose exceeds D. Hence "indirect" until the direct test below.

**Direct test (CUDA T4, 22 Dec): holds.** The 2³ batch ran X4's none arm on each of 7 seeds at z = 30, 300, 3000 and
30000 (x = 45 to 4.5×10⁷). Every echo is below D_eff = 1.736×10⁻³ and every echo at z ≥ 300 is above 0.90 D_eff:
ratios 0.970 to 0.972 at z = 30, 0.998 at 300, 0.9985 at 3000, 0.9986 at 30000. So the ceiling is approached from below
and not crossed across three decades of dose (section below). These are CUDA numbers; the MI300X reading above stays
separate.

## The kernel scoring
"Fit" is a misnomer: nothing is fitted. The script applies the rule frozen on 2026-11-21 in
[`research/theory/README.md`](../research/theory/README.md) (L-a level, L-b order, L-c direction, R_v check) to the
committed result files. It needs no GPU:

```bash
python -m research.theory.fit_kernel results/mi300x_2026-12-19/prereg_v3
```

**Seen before scoring: the dose is heavy-tailed.** One arm's logged dose (seed 1, step 1000, Px10) has mean x̄ ≈ 720,916
while the median x ≈ 2.87. The mean is dominated by coordinates with tiny v. The frozen rule evaluates the law at
x̄, so where x̄ is this large it predicts π close to 1 and an enormous R_v, and the R_v check has little force. The
rule is left as frozen; the script also prints the prediction at the 10% and 90% quantiles. **So L-a mostly tests
whether π_meas is near 1: do not read a pass as support for the law's dose dependence.** The script therefore reports,
beside the frozen mean gap, the median gap per cell and each seed's residual (π measured − π predicted). A fit that rests
on the mean alone, driven by the saturated tail, is weak support.

The frozen rule says to report "k of 3 seeds", but prereg-v3 has 7 E1 seeds (3 in the β arms). The frozen text is not
edited; the script uses every seed a cell has and shows the count.

## Two statements that changed
- **Prop 2:** `k* = log C / log(β1/√β2)` holds with C = √((1−β2)/(1−β1²)) ≈ 0.513, not the 1.165 of |m| ≤ C√v.
- **Prop 4:** scale-equivariance plus keeping the bound does not give uniqueness (m' = 0 also qualifies). Uniqueness
  holds for "leaves the update direction unchanged", or "smallest edit of m that does not raise |m|/√v".

Prop 3's x_c was not defined anywhere in the repo; it is defined there as the crossing of the two echo bounds, 1.70.

## Result (22 Dec, Kaggle CPU kernel, branch `theory/tau0-fit-notes` at b0bcb4f)
Exploratory, as frozen: k of n cells, no p-values.

- **L-a: 14 of 16 cells pass, so the law does not hold** (it needs all). The two misses, E1 step 1000 c = 10 (mean gap
  0.177) and E2 β2 = 0.999 c = 30 (0.155), are both in the known-bias direction (π_meas < π_pred).
- **L-c: no contradiction.** No cell has π_meas above π_pred.
- **L-b: not testable.** At every cell's x̄ the prediction is 0.993 to 1.000, so no pair differs by 0.05.
- **R_v check: fails in 44 of 64 seed-cells.**
- **Every one of the 64 per-seed residuals is negative** (−0.015 to −0.298). Median and mean gaps agree within
  0.035 in every cell, so no single seed drives a cell. But every prediction sits at the saturated tail (x̄ from
  1.1×10² to 3.4×10⁷), so the L-a passes say only "π_meas is within 0.15 of 1". The measured π is 0.70 to 0.98 and
  higher at c = 30 than at c = 10 in 6 of 8 cell pairs, a dose pattern that a prediction pinned at 1 cannot show. At
  the 10% and 90% quantiles of x the prediction spans 0.001 to 1.000, which brackets every measured π. **This is weak
  support at best:** the level check passes because the frozen rule evaluates the law at a mean that the tail
  dominates.

### Diagnosis: the test averaged the dose, not the prediction
Prop 1 is a law for one coordinate: each coordinate i has its own dose x_i and its own π(x_i). The frozen rule
collapses the dose first. It takes x̄, the |u|-weighted mean of x_i over the hit coordinates
(`research/autopsy/probes.py`, `dose_meter`), and evaluates the law once at that mean. π(x) is nonlinear and goes to
1 as x grows, so π(x̄) is not the aggregate of the π(x_i). With a tail this heavy (x̄ ≈ 720,916 against a median of
2.87 in seed 1, step 1000, Px10), that single evaluation lands at π ≈ 1 whatever the bulk of coordinates does. The
failure above is real under the frozen rule, but it comes from the aggregation, so it is not a refutation of Prop 1.
Prop 1 is unchanged.

**The per-coordinate doses are not in the committed logs.** For each Px arm, `dose_meter` keeps only `num` and `den`
(which give x̄), the unweighted 10/50/90% quantiles of x, and the triage features (`log_x_mean`, `frac_knee`, ...).
The planted gradient G and the pre-spike v are not saved for the prereg-v3 dose arms. The safetensors under
`results/mi300x_2026-12-19/extra/localizer/` come from other runs (spikes at steps 160 and 480, seeds 0 to 4). The
corrected table can't be computed from these files.

**Verdict: the mean-dose test of Prop 1 is inconclusive because the dose is heavy-tailed.** It neither supports nor
refutes the per-coordinate law. Prop 1 stays untested under the correct aggregation.

### Re-spec for a future run: binned dose
To be frozen before the next run that logs it. The rule frozen on 2026-11-21 and its README stay as they are.

- **Logging.** In `dose_meter`, for each Px arm, keep a histogram of x_i over the hit coordinates (G_i ≠ 0, window
  steps pooled) in fixed log-spaced bins: 10⁻⁴ to 10⁹, 4 bins a decade, plus an underflow and an overflow bin.
  Keep two weights per bin: the count and Σ|u_i| (the weight x̄ already uses). This adds no fork and stores a few
  hundred numbers per arm.
- **Prediction.** For each bin b, evaluate the kernel at the bin's geometric centre x_b, giving the A_none, A_v and
  A_mv that `coupling.predict` computes inside. It returns only π and R_v, and it is frozen, so a new helper exposes
  them. Then aggregate the per-bin loss terms, not the dose:
  π_agg = 1 − Σ_b w_b (A_none² − A_mv²) / Σ_b w_b (A_v² − A_mv²) and R_v,agg = Σ_b w_b A_v² / Σ_b w_b A_mv², with
  w_b = Σ|u_i|. This mirrors the measured π, which is a ratio of loss differences summed over all coordinates. A
  plain weighted mean of the per-bin π is reported beside it, not scored.
- **Assumption, stated.** The |u| weight stands in for each coordinate's share of the loss, i.e. curvature times
  displacement. Curvature is not logged. If the localizer's HVP is run on the same fork, weighting each bin by its
  curvature checks this assumption.
- **Scoring.** L-a, L-b, L-c and the R_v check as frozen, with π_agg and R_v,agg in place of the values at x̄.
  Report k of n cells and every seed's residual.

The script's full output follows.

### R-F2 scored on prereg-v3 (exploratory, zero fitted parameters)

L-a: 14 of 16 testable cells pass (the law holds only if all do). L-b: 0 of 0 pairs with a predicted order fall in it; 0 pairs skipped for lack of a prediction.

| Cell | c (as at beta2 = 0.95) | seeds | pi measured | pi predicted | mean gap | median gap | L-a | R_v fails |
|---|---|---|---|---|---|---|---|---|
| E1 1000 | 10 | 7 | 0.823 | 1.000 | 0.177 | 0.165 | miss: known bias direction | 4 of 7 |
| E1 1000 | 30 | 7 | 0.955 | 1.000 | 0.045 | 0.045 | pass | 4 of 7 |
| E1 1800 | 10 | 7 | 0.872 | 1.000 | 0.128 | 0.114 | pass | 4 of 7 |
| E1 1800 | 30 | 7 | 0.979 | 1.000 | 0.021 | 0.021 | pass | 4 of 7 |
| b1 0.8 | 10 | 3 | 0.893 | 1.000 | 0.107 | 0.141 | pass | 2 of 3 |
| b1 0.8 | 30 | 3 | 0.977 | 1.000 | 0.023 | 0.021 | pass | 2 of 3 |
| b1 0.95 | 10 | 3 | 0.862 | 1.000 | 0.138 | 0.133 | pass | 3 of 3 |
| b1 0.95 | 30 | 3 | 0.966 | 1.000 | 0.034 | 0.036 | pass | 3 of 3 |
| E2 0.95 | 10 | 3 | 0.858 | 1.000 | 0.142 | 0.140 | pass | 3 of 3 |
| E2 0.95 | 30 | 3 | 0.866 | 1.000 | 0.134 | 0.127 | pass | 3 of 3 |
| E2 0.99 | 10 | 3 | 0.893 | 1.000 | 0.107 | 0.114 | pass | 2 of 3 |
| E2 0.99 | 30 | 3 | 0.892 | 1.000 | 0.108 | 0.101 | pass | 2 of 3 |
| E2 0.999 | 10 | 3 | 0.879 | 0.993 | 0.115 | 0.116 | pass | 3 of 3 |
| E2 0.999 | 30 | 3 | 0.844 | 0.999 | 0.155 | 0.154 | miss: known bias direction | 3 of 3 |
| E2 0.99 ten | 10 | 3 | 0.858 | 1.000 | 0.142 | 0.130 | pass | 1 of 3 |
| E2 0.99 ten | 30 | 3 | 0.968 | 1.000 | 0.032 | 0.032 | pass | 1 of 3 |

| Cell | c | seed | x_bar | pi measured | pi at x_bar | residual (meas - pred) | at x q10 | at x q90 |
|---|---|---|---|---|---|---|---|---|
| E1 1000 | 10 | 1 | 7.209e+05 | 0.806 | 1.000 | -0.194 | 0.007 | 1.000 |
| E1 1000 | 10 | 2 | 7.643e+05 | 0.895 | 1.000 | -0.105 | 0.024 | 1.000 |
| E1 1000 | 10 | 3 | 9.535e+05 | 0.835 | 1.000 | -0.165 | 0.020 | 1.000 |
| E1 1000 | 10 | 4 | 8.003e+05 | 0.809 | 1.000 | -0.191 | 0.013 | 1.000 |
| E1 1000 | 10 | 5 | 7.802e+05 | 0.866 | 1.000 | -0.134 | 0.012 | 1.000 |
| E1 1000 | 10 | 6 | 8.738e+05 | 0.702 | 1.000 | -0.298 | 0.023 | 1.000 |
| E1 1000 | 10 | 7 | 7.44e+05 | 0.845 | 1.000 | -0.155 | 0.013 | 1.000 |
| E1 1000 | 30 | 1 | 5.102e+06 | 0.955 | 1.000 | -0.045 | 0.057 | 1.000 |
| E1 1000 | 30 | 2 | 6.077e+06 | 0.957 | 1.000 | -0.043 | 0.181 | 1.000 |
| E1 1000 | 30 | 3 | 7.597e+06 | 0.961 | 1.000 | -0.039 | 0.151 | 1.000 |
| E1 1000 | 30 | 4 | 5.838e+06 | 0.933 | 1.000 | -0.067 | 0.108 | 1.000 |
| E1 1000 | 30 | 5 | 5.626e+06 | 0.981 | 1.000 | -0.019 | 0.099 | 1.000 |
| E1 1000 | 30 | 6 | 7.174e+06 | 0.951 | 1.000 | -0.049 | 0.172 | 1.000 |
| E1 1000 | 30 | 7 | 5.798e+06 | 0.945 | 1.000 | -0.055 | 0.105 | 1.000 |
| E1 1800 | 10 | 1 | 1.742e+05 | 0.940 | 1.000 | -0.060 | 0.008 | 1.000 |
| E1 1800 | 10 | 2 | 1.391e+05 | 0.801 | 1.000 | -0.199 | 0.024 | 1.000 |
| E1 1800 | 10 | 3 | 1.055e+05 | 0.890 | 1.000 | -0.110 | 0.014 | 1.000 |
| E1 1800 | 10 | 4 | 1.229e+05 | 0.895 | 1.000 | -0.105 | 0.015 | 1.000 |
| E1 1800 | 10 | 5 | 1.821e+05 | 0.832 | 1.000 | -0.168 | 0.029 | 1.000 |
| E1 1800 | 10 | 6 | 1.616e+05 | 0.886 | 1.000 | -0.114 | 0.015 | 1.000 |
| E1 1800 | 10 | 7 | 1.44e+05 | 0.859 | 1.000 | -0.141 | 0.023 | 1.000 |
| E1 1800 | 30 | 1 | 1.327e+06 | 0.977 | 1.000 | -0.023 | 0.067 | 1.000 |
| E1 1800 | 30 | 2 | 1.157e+06 | 0.981 | 1.000 | -0.019 | 0.178 | 1.000 |
| E1 1800 | 30 | 3 | 8.638e+05 | 0.982 | 1.000 | -0.018 | 0.114 | 1.000 |
| E1 1800 | 30 | 4 | 1.016e+06 | 0.975 | 1.000 | -0.025 | 0.116 | 1.000 |
| E1 1800 | 30 | 5 | 1.527e+06 | 0.979 | 1.000 | -0.021 | 0.209 | 1.000 |
| E1 1800 | 30 | 6 | 1.311e+06 | 0.985 | 1.000 | -0.015 | 0.122 | 1.000 |
| E1 1800 | 30 | 7 | 1.208e+06 | 0.978 | 1.000 | -0.022 | 0.170 | 1.000 |
| b1 0.8 | 10 | 1 | 1.513e+05 | 0.976 | 1.000 | -0.024 | 0.005 | 1.000 |
| b1 0.8 | 10 | 2 | 1.16e+05 | 0.859 | 1.000 | -0.141 | 0.008 | 1.000 |
| b1 0.8 | 10 | 3 | 9.922e+04 | 0.844 | 1.000 | -0.156 | 0.015 | 1.000 |
| b1 0.8 | 30 | 1 | 1.091e+06 | 0.968 | 1.000 | -0.032 | 0.043 | 1.000 |
| b1 0.8 | 30 | 2 | 8.85e+05 | 0.985 | 1.000 | -0.015 | 0.069 | 1.000 |
| b1 0.8 | 30 | 3 | 8.024e+05 | 0.979 | 1.000 | -0.021 | 0.123 | 1.000 |
| b1 0.95 | 10 | 1 | 1.234e+05 | 0.827 | 1.000 | -0.173 | 0.004 | 1.000 |
| b1 0.95 | 10 | 2 | 1.794e+05 | 0.867 | 1.000 | -0.133 | 0.020 | 1.000 |
| b1 0.95 | 10 | 3 | 1.441e+05 | 0.891 | 1.000 | -0.109 | 0.004 | 1.000 |
| b1 0.95 | 30 | 1 | 1.054e+06 | 0.964 | 1.000 | -0.036 | 0.033 | 1.000 |
| b1 0.95 | 30 | 2 | 1.538e+06 | 0.964 | 1.000 | -0.036 | 0.148 | 1.000 |
| b1 0.95 | 30 | 3 | 1.219e+06 | 0.970 | 1.000 | -0.030 | 0.039 | 1.000 |
| E2 0.95 | 10 | 1 | 2.009e+04 | 0.860 | 1.000 | -0.140 | 0.007 | 1.000 |
| E2 0.95 | 10 | 2 | 2.851e+04 | 0.852 | 1.000 | -0.148 | 0.012 | 1.000 |
| E2 0.95 | 10 | 3 | 3.431e+04 | 0.863 | 1.000 | -0.137 | 0.007 | 1.000 |
| E2 0.95 | 30 | 1 | 1.648e+05 | 0.873 | 1.000 | -0.127 | 0.062 | 1.000 |
| E2 0.95 | 30 | 2 | 2.377e+05 | 0.840 | 1.000 | -0.160 | 0.101 | 1.000 |
| E2 0.95 | 30 | 3 | 2.769e+05 | 0.886 | 1.000 | -0.114 | 0.061 | 1.000 |
| E2 0.99 | 10 | 1 | 5.27e+06 | 0.881 | 1.000 | -0.119 | 0.001 | 1.000 |
| E2 0.99 | 10 | 2 | 2.074e+06 | 0.886 | 1.000 | -0.114 | 0.001 | 1.000 |
| E2 0.99 | 10 | 3 | 3.249e+06 | 0.912 | 1.000 | -0.088 | 0.001 | 1.000 |
| E2 0.99 | 30 | 1 | 3.41e+07 | 0.899 | 1.000 | -0.101 | 0.009 | 1.000 |
| E2 0.99 | 30 | 2 | 1.379e+07 | 0.877 | 1.000 | -0.123 | 0.009 | 1.000 |
| E2 0.99 | 30 | 3 | 2.121e+07 | 0.901 | 1.000 | -0.099 | 0.013 | 1.000 |
| E2 0.999 | 10 | 1 | 184.1 | 0.878 | 0.993 | -0.116 | 0.001 | 0.941 |
| E2 0.999 | 10 | 2 | 112.1 | 0.879 | 0.989 | -0.111 | 0.001 | 0.947 |
| E2 0.999 | 10 | 3 | 467.8 | 0.879 | 0.997 | -0.118 | 0.001 | 0.947 |
| E2 0.999 | 30 | 1 | 1134 | 0.849 | 0.999 | -0.150 | 0.010 | 0.993 |
| E2 0.999 | 30 | 2 | 705.2 | 0.845 | 0.998 | -0.154 | 0.006 | 0.994 |
| E2 0.999 | 30 | 3 | 2890 | 0.840 | 1.000 | -0.160 | 0.008 | 0.994 |
| E2 0.99 ten | 10 | 1 | 3.257e+04 | 0.870 | 1.000 | -0.130 | 0.003 | 0.999 |
| E2 0.99 ten | 10 | 2 | 1.8e+04 | 0.826 | 1.000 | -0.174 | 0.002 | 0.999 |
| E2 0.99 ten | 10 | 3 | 7.655e+04 | 0.878 | 1.000 | -0.122 | 0.003 | 0.999 |
| E2 0.99 ten | 30 | 1 | 1.993e+05 | 0.970 | 1.000 | -0.030 | 0.024 | 1.000 |
| E2 0.99 ten | 30 | 2 | 1.128e+05 | 0.966 | 1.000 | -0.034 | 0.021 | 1.000 |
| E2 0.99 ten | 30 | 3 | 4.811e+05 | 0.968 | 1.000 | -0.032 | 0.026 | 1.000 |

## Coarse-dose extension (zero GPU, committed logs only)

The R-F2 test above is an aggregation artifact, not a refutation: it applied the per-coordinate law at x̄, which
the tail pins at π ≈ 1. The logs hold x̄ and the unweighted 10/50/90% quantiles of x over the hit coordinates
(`dose_meter`), not per-coordinate x. Three scripts use only those. All are exploratory, have zero fitted
parameters in the law, and run in CI on `results/mi300x_2026-12-19/prereg_v3` (`research/tests/test_coarse_dose.py`
prints their tables into the CI log). `propositions.md` and `coupling.py` are unchanged.

**Coarse-dose kernel** (`coarse_dose_kernel.py`). The dose histogram is rebuilt from (q10, q50, q90) in two ways: `pc`,
a density constant in log x between the quantiles (6 bins), and `ln`, a log-normal fitted to q50 and the 10–90
spread (7 equal-probability bins). Prop 1's π(x) is applied per bin and the bins are combined with the PR #73 rule
unchanged (|u|-weighted ratio of sums). Per-bin |u| is not logged; it is modelled as Adam's step on a coordinate of
dose x, and the x̄ that model implies is printed beside the logged x̄ as a check. The gap between `pc` and `ln` is the
reconstruction's sensitivity.

**Distribution of π(x_i)** (`distribution_kernel.py`). π is increasing in x in every cell (a CPU test checks this on a
grid), so the 10/50/90% quantiles of π(x_i) across coordinates are π at the logged x quantiles, exactly. The table
asks whether each seed's measured π, one aggregate per arm, lies inside the predicted interquartile range (IQR from
each reconstruction) and inside the predicted 10–90% range.

**Triage from free stats** (`triage_from_stats.py`). Features are Prop 3's phase-boundary distances log(x̄/x_c),
log(q50/x_c), log(q90/x_c) with x_c = ((1−β1)/(1−β1/√β2))², and the memory left in v, horizon·(1−β2). Label:
malignant if Y(none) > 2σ_chaos at the cell's last probe (also scored at `repair/triage.py`'s 0.01 nats). A one-split
stump is fitted and scored leave-one-seed-out against the majority rule. No cell has a probe 300 steps after
the spike, so the label is read at the last probe (19 to 999 steps after). ρ0 is not logged in the
prereg-v3 files and is left out. If the stump does not beat the majority rule, it is reported as a negative result.

### Results (CI run of PR #77 on the committed prereg-v3 logs; 64 seed-cells: E1 seeds 1–7, the other cells 1–3)

**Coarse-dose kernel.** Binning removes the saturation: π_agg is 0.59 to 0.83 (piecewise-constant) where the frozen
rule gave about 1.00. It now errs the other way. It predicts **less** π than measured in 63 of 64 seed-cells (pc; 60 of 64
for ln), by 0.08 to 0.29 per cell (mean gap). L-a (mean gap within 0.15) passes in 5 of 16 cells; L-b (order of the
predicted gaps of 0.05 or more) holds in 8 of 10 pairs; the R_v check fails in 52 of 64 seed-cells. The two
reconstructions agree within 0.14 per seed-cell (largest at β2 = 0.999), so the bias is not the bin shape. Two
things it may be, neither tested here: the modelled |u| weights (the x̄ they imply is 0.18 to 2.4 times the logged
x̄, last column), and the hit-coordinate quantiles, which leave out the coordinates the spike did not touch.

| Cell | c (as at beta2 = 0.95) | seeds | pi measured | pi_agg pc | pi_agg ln | pi pc count | mean gap pc | mean gap ln | L-a (pc) | implied x_bar / logged (pc, median) |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 1000 | 10 | 7 | 0.823 | 0.690 | 0.697 | 0.593 | 0.148 | 0.152 | pass | 0.175 |
| E1 1000 | 30 | 7 | 0.955 | 0.796 | 0.807 | 0.734 | 0.159 | 0.148 | miss: contradicts | 0.188 |
| E1 1800 | 10 | 7 | 0.872 | 0.744 | 0.790 | 0.652 | 0.128 | 0.106 | pass | 0.396 |
| E1 1800 | 30 | 7 | 0.979 | 0.831 | 0.871 | 0.774 | 0.148 | 0.108 | pass | 0.406 |
| b1 0.8 | 10 | 3 | 0.893 | 0.699 | 0.712 | 0.552 | 0.194 | 0.181 | miss: contradicts | 0.776 |
| b1 0.8 | 30 | 3 | 0.977 | 0.786 | 0.810 | 0.687 | 0.191 | 0.167 | miss: contradicts | 0.837 |
| b1 0.95 | 10 | 3 | 0.862 | 0.625 | 0.634 | 0.571 | 0.236 | 0.228 | miss: contradicts | 1.44 |
| b1 0.95 | 30 | 3 | 0.966 | 0.738 | 0.751 | 0.699 | 0.228 | 0.215 | miss: contradicts | 1.46 |
| E2 0.95 | 10 | 3 | 0.858 | 0.692 | 0.712 | 0.588 | 0.166 | 0.146 | miss: contradicts | 2.3 |
| E2 0.95 | 30 | 3 | 0.866 | 0.787 | 0.817 | 0.717 | 0.079 | 0.074 | pass | 2.38 |
| E2 0.99 | 10 | 3 | 0.893 | 0.722 | 0.694 | 0.480 | 0.171 | 0.199 | miss: contradicts | 1.03 |
| E2 0.99 | 30 | 3 | 0.892 | 0.777 | 0.775 | 0.597 | 0.116 | 0.117 | pass | 1.25 |
| E2 0.999 | 10 | 3 | 0.879 | 0.588 | 0.459 | 0.263 | 0.291 | 0.420 | miss: contradicts | 0.594 |
| E2 0.999 | 30 | 3 | 0.844 | 0.667 | 0.608 | 0.404 | 0.177 | 0.236 | miss: contradicts | 0.628 |
| E2 0.99 ten | 10 | 3 | 0.858 | 0.659 | 0.610 | 0.431 | 0.199 | 0.248 | miss: contradicts | 0.21 |
| E2 0.99 ten | 30 | 3 | 0.968 | 0.739 | 0.734 | 0.574 | 0.229 | 0.234 | miss: contradicts | 0.259 |

**Distribution of π(x_i).** The measured aggregate π lies inside the predicted per-coordinate IQR in 61 of 64
seed-cells (pc) and 53 of 64 (ln), and inside the 10–90% range in 64 of 64. This is a weak check: the predicted IQR
is wide (its lower end is below 0.53 in 15 of 16 cells and its upper end 0.93 or more in 15 of 16), so most
aggregates in the measured range fall inside. The one cell it
rejects is E2 β2 = 0.999 at c = 10 (predicted q75 0.62, measured 0.88; 0 of 3). It shows that the measured π is a
value the per-coordinate law produces for many coordinates, not that the law predicts it.

| Cell | c (as at beta2 = 0.95) | seeds | pred q10 | pred q25 (pc) | pred q50 | pred q75 (pc) | pred q90 | meas q10 | meas q50 | meas q90 | in IQR pc | in IQR ln | in 10-90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 1000 | 10 | 7 | 0.013 | 0.115 | 0.842 | 0.998 | 1.000 | 0.765 | 0.835 | 0.877 | 7 of 7 | 7 of 7 | 7 of 7 |
| E1 1000 | 30 | 7 | 0.108 | 0.527 | 0.978 | 1.000 | 1.000 | 0.940 | 0.955 | 0.969 | 7 of 7 | 7 of 7 | 7 of 7 |
| E1 1800 | 10 | 7 | 0.015 | 0.249 | 0.981 | 0.999 | 1.000 | 0.819 | 0.886 | 0.913 | 7 of 7 | 5 of 7 | 7 of 7 |
| E1 1800 | 30 | 7 | 0.122 | 0.734 | 0.998 | 1.000 | 1.000 | 0.976 | 0.979 | 0.983 | 7 of 7 | 5 of 7 | 7 of 7 |
| b1 0.8 | 10 | 3 | 0.008 | 0.098 | 0.877 | 0.998 | 1.000 | 0.847 | 0.859 | 0.953 | 3 of 3 | 3 of 3 | 3 of 3 |
| b1 0.8 | 30 | 3 | 0.069 | 0.485 | 0.984 | 1.000 | 1.000 | 0.970 | 0.979 | 0.984 | 3 of 3 | 3 of 3 | 3 of 3 |
| b1 0.95 | 10 | 3 | 0.004 | 0.039 | 0.578 | 0.995 | 1.000 | 0.835 | 0.867 | 0.886 | 3 of 3 | 3 of 3 | 3 of 3 |
| b1 0.95 | 30 | 3 | 0.039 | 0.257 | 0.907 | 0.999 | 1.000 | 0.964 | 0.964 | 0.969 | 3 of 3 | 3 of 3 | 3 of 3 |
| E2 0.95 | 10 | 3 | 0.007 | 0.082 | 0.844 | 0.998 | 1.000 | 0.853 | 0.860 | 0.863 | 3 of 3 | 3 of 3 | 3 of 3 |
| E2 0.95 | 30 | 3 | 0.062 | 0.440 | 0.979 | 1.000 | 1.000 | 0.846 | 0.873 | 0.883 | 3 of 3 | 2 of 3 | 3 of 3 |
| E2 0.99 | 10 | 3 | 0.001 | 0.014 | 0.515 | 0.999 | 1.000 | 0.882 | 0.886 | 0.907 | 3 of 3 | 3 of 3 | 3 of 3 |
| E2 0.99 | 30 | 3 | 0.009 | 0.114 | 0.902 | 1.000 | 1.000 | 0.881 | 0.899 | 0.900 | 3 of 3 | 3 of 3 | 3 of 3 |
| E2 0.999 | 10 | 3 | 0.001 | 0.003 | 0.030 | 0.621 | 0.947 | 0.878 | 0.879 | 0.879 | 0 of 3 | 0 of 3 | 3 of 3 |
| E2 0.999 | 30 | 3 | 0.008 | 0.029 | 0.219 | 0.934 | 0.994 | 0.841 | 0.845 | 0.848 | 3 of 3 | 0 of 3 | 3 of 3 |
| E2 0.99 ten | 10 | 3 | 0.003 | 0.016 | 0.270 | 0.977 | 0.999 | 0.835 | 0.870 | 0.876 | 3 of 3 | 3 of 3 | 3 of 3 |
| E2 0.99 ten | 30 | 3 | 0.024 | 0.128 | 0.763 | 0.997 | 1.000 | 0.966 | 0.968 | 0.969 | 3 of 3 | 3 of 3 | 3 of 3 |

**Triage from free stats.** On the 2σ_chaos label it is a **negative result**: the stump does not beat the majority
rule (7-seed cells: 0.929 vs 0.929, 42 rows; all cells: 0.906 vs 0.906, 96 rows; it picks the constant "malignant"
in every fold). The label is nearly one class because σ_chaos in these files is 2×10⁻⁸ to 6×10⁻⁵ nats, so 2σ_chaos
marks almost any positive Y as malignant (39 of 42 and 87 of 96 rows).

| Label, rows | LOSO accuracy | majority | benign → benign / malignant | malignant → benign / malignant | rule on all rows |
|---|---|---|---|---|---|
| > 2σ_chaos, 7-seed cells (42) | 0.929 | 0.929 | 0 / 3 | 0 / 39 | constant: malignant |
| > 2σ_chaos, all cells (96) | 0.906 | 0.906 | 0 / 9 | 0 / 87 | constant: malignant |
| > 0.01 nats, 7-seed cells (42) | 0.762 | 0.524 | 14 / 6 | 4 / 18 | log(x̄/x_c) > 11.5 |
| > 0.01 nats, all cells (96) | 0.844 | 0.573 | 32 / 9 | 6 / 49 | log(x̄/x_c) > 8.96 |

At 0.01 nats the stump beats the majority rule, but the split is a dose-size split, not a phase-boundary result.
Every c = 1 arm is benign at that label (32 of 32) and every arm with a larger planted dose than c = 10 is
malignant; the c = 10 arms are split (12 of 23 at or below 0.01 nats, Y from 0.004 to 0.10). The threshold falls
between c = 1 (log(x̄/x_c) 6.5 to 8.5) and the larger doses, and the c = 10 arms are where it errs. Within a planted dose the free stats do not separate benign from malignant.

## Kernel-fix research and Prop 1's placement (22 Dec, PR #78; zero GPU, committed logs only)

The coarse-dose kernel above under-predicts π in 63 of 64 seed-cells. PR #78 asked whether any correction without a
fitted parameter closes that gap. **None does.** Prop 1 is therefore placed as a per-coordinate lemma (Jasraj
approved the placement, 22 Dec). The full write-ups are in `docs/theory/`:
[`kernel_literature_fix.md`](theory/kernel_literature_fix.md), [`kernel_fix_hypotheses.md`](theory/kernel_fix_hypotheses.md),
[`kernel_novel_methods.md`](theory/kernel_novel_methods.md) and [`kernel_fix_recommendation.md`](theory/kernel_fix_recommendation.md).
The numbers come from the CI run of `research/tests/test_kernel_fix.py` and `research/tests/test_kernel_novel.py`.

- **Literature:** no published per-coordinate → aggregate correction can be tested with x̄ and the 10/50/90%
  quantiles. Gao's overlap factor needs per-coordinate pairs, Bai's criterion the preconditioned Hessian, and Xu's
  valuation adjoint weights.
- **Hypotheses:**
  - ε floor: refuted. It lowers π (mean shift −0.021 to −0.119).
  - Bias correction: refuted (shift ≤ 0.0005).
  - Number of bins: refuted. The result has converged by 7 bins.
  - Count vs |u| weighting: refuted. Count is worse (mean residual +0.292); weighting by x overshoots (−0.098). Measured
    π lies between the count and x predictions in 64 of 64. This answers the "modelled |u| weights" question left open
    above: the weight is where the gap lives, but the logs do not identify it.
  - Cross-coordinate coupling: cannot be tested with these logs. The one proxy, cos(g, m), shows nothing
    (r = +0.053). With a Hessian that couples coordinates, π has no bound at all.
  - Direct output: supported. X4's measured / predicted displacement is 0.978–0.994 (none arm) and 0.995–1.007 (undo-v
    arm) at z = 2–30, both spike steps.
- **Zero-parameter methods:**
  - Certified bracket over every dose law with the logged quantiles: contains measured π in 10 (count), 25 (|u|) and
    0–3 (x) of 64, and the misses are one-sided.
  - Maximum entropy: at best under-predicts in 52 of 64 (|u|, mean residual +0.064).
  - Curvature-free hull: always contains measured π (64 of 64), but its width is about 0.95, so it says nothing.
- A dose-power weight fitted per cell matches every cell, but it is a fitted parameter. Fitted on 15 cells and applied
  to the 16th, it lands within 2 SE in only 2 of 16, so it is not reported as a result.

**What Prop 1 says now.** For one coordinate hit with dose x, the kernel gives its displacement under each arm and its
protection share π(x). It makes no claim about the held-out-loss aggregate. Going from displacement to loss needs each
coordinate's curvature weight h_i x_i, and once curvature couples coordinates it also needs the off-diagonal terms.
The logs hold neither. Props 2–5 and the protective-v result (C-2 in `docs/SUMMARY.md`) carry the theory. Prop 1
explains why v protects, per coordinate. The gap is also the reason to prefer paired shrink over a repair computed from
the kernel: paired shrink keeps its form when the gradient is rescaled, and needs no curvature weight.

**To test the aggregate later** takes new logging, read-only at the spike step:

- dose quantiles weighted by a Hutchinson estimate of diag(H), with x̄ taken over the same coordinates as the quantiles;
- δ_aᵀHδ_b over the three arms, which three Hessian-vector products give.

## Module-level 2³ and its ride-alongs (CUDA, Kaggle T4; never pooled with MI300X)

Run 22 Dec on Kaggle 2 × T4, 11M model, planted spike `corrupt_batch` c = 30 at s = 1000, fork at τ = 0, 7 seeds. Every
job carries a PASS session gate (`results/kaggle_module_2x3_2026-12-22/gates/`), and the Pl_0 replay equals B\* bit for
bit. Scored in CI by `research/tests/test_module2x3_results.py` (PR #80) under the rules frozen in
[`docs/research/spec_module_2x3.md`](research/spec_module_2x3.md). Y(a) = val(arm) − val(B\*) at s + 300, in nats;
a = (QKV, MLP, LN), 1 = the group keeps the spiked moments. Every other parameter keeps the spiked moments in all eight
arms.

**Placebo floor.** σ_chaos = 1.317×10⁻⁷ nats (RMS of the per-seed SDs of four weight placebos; SD of all 28 pooled:
1.203×10⁻⁷). The deterministic fork makes this floor tiny, so the 2σ half of the "real" rule is nearly empty here and
the exact sign-flip test (smallest p with 7 seeds: 1/128 = 0.0078) does the work.

**Mean Y(a) over 7 seeds**

| 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 | full `U_mv` |
|---|---|---|---|---|---|---|---|---|
| 0.0104 | 0.0127 | 0.0277 | 0.0291 | 0.0150 | 0.0169 | 0.0334 | 0.0350 | 0.0010 |

**Effects at s + 300 (scored)**

| Effect | Mean | 95% BCa CI | Sign-flip p | Real |
|---|---|---|---|---|
| QKV | 0.00511 | [0.00360, 0.00657] | 0.0078 | yes |
| MLP | 0.01755 | [0.01567, 0.01915] | 0.0078 | yes |
| LN | 0.00179 | [0.00135, 0.00211] | 0.0078 | yes |
| QKV × MLP | 0.00068 | [−0.00044, 0.00188] | 0.18 | no |
| QKV × LN | −0.00008 | [−0.00027, 0.00013] | 0.26 | no |
| MLP × LN | −0.00029 | [−0.00060, −0.00008] | 0.031 | yes (tiny) |
| QKV × MLP × LN | 0.00018 | [−0.00007, 0.00078] | 0.27 | no |

**Shapley shares and the unattributed residual**

| Part | Mean (nats) | 95% BCa CI | Share of groups' part | Share of all damage `U_mv` removes |
|---|---|---|---|---|
| φ_MLP | 0.01761 | [0.01579, 0.01914] | 71.5% | 51.8% |
| φ_QKV | 0.00517 | [0.00360, 0.00673] | 21.0% | 15.2% |
| φ_LN | 0.00185 | [0.00160, 0.00220] | 7.5% | 5.4% |
| groups, Y(111) − Y(000) | 0.02463 | [0.02377, 0.02547] | 100% | 72.5% |
| outside, Y(000) − Y(full `U_mv`) | 0.00934 | [0.00677, 0.01127] | — | 27.5% |

The three shares sum to Y(111) − Y(000), as Prop 5 states. By the spec's reading: three real main effects and small
interactions, so the damage adds across groups, with MLP carrying most of it. MLP × LN passes the frozen rule
(p = 0.031) but is 1.6% of the MLP effect, and the seven contrasts carry no multiple-test correction (at 0.05 / 7 it
would not pass). The spec says a real interaction makes the 24-arm w/m/v-per-module variant worth asking for. This
interaction is too small to justify that, so this note does not ask for it.

**Secondary horizons (reported, not scored).** At s + 20 the groups' part is 0.309 nats and QKV × MLP is real (0.068);
at s + 100 it is 0.0366 with QKV × MLP 0.0053 (p = 0.016). By s + 300 that coupling is gone: QKV and MLP interact early
and the interaction fades.

**Limitation: 28% unattributed.** The outside part, 0.0093 nats (27.5% of what `U_mv` removes), is held by the moments
of `attn.c_proj`, `wte` (tied with `lm_head`) and `wpe`, which are in no group. It is reported as its own row. It is not
folded into the baseline, and the 2³ does not say which of the three parameters holds it. The split is also between
groups of moments (m and v together), for one planted spike type, one step and one model size.

**Ride-along (a), direct ceiling test (Prop 3): holds.** D_eff = `damage_law.echo(1e9, lrs)` = 1.736×10⁻³ for every
seed.

| z (x = (1−β2)z²) | echo / D_eff, 7 seeds |
|---|---|
| 30 (45) | 0.9702 to 0.9718 |
| 300 (4500) | 0.9977 to 0.9978 |
| 3000 (4.5×10⁵) | 0.9985 |
| 30000 (4.5×10⁷) | 0.9986 |

Every ratio is ≤ 1.05 and every ratio at z ≥ 300 is ≥ 0.90, so the frozen rule says "holds" in 7 of 7. The seeds
barely differ, because the echo of a planted uniform dose is mostly Adam's arithmetic. The test's strength comes from
the three decades of dose, not from the seed count.

**Ride-along (b), blind step (Prop 2): untestable.** Testable in 0 of 7 seeds (B0's Σm²/Σv at age 0 < 0.8 R0 in all).
Observed k = 1 in six seeds and 6 in seed 3; k* = 9.75 to 11.2; κ value 8.37. The exact-value claim is not rescued.
This is the third attempt. Prop 2 stays invariance-only, and no further attempts are made (Jasraj, 22 Dec).

**Coordinate-level localization goes to the appendix (Jasraj, 22 Dec).** PR #58's C3 operator ran at c = 1, which is
the wrong regime: the malignant regime is c = 10 and 30. It is kept as a negative result for the appendix and is not
rerun at c = 10 or 30, so no GPU is spent on it. Bclamp's 47–79% band rewrite makes it a negative control only, not a
fair repair baseline. The localizer picked nothing, or embeddings only, which confirms the coordinate-level negative
result. The module-level 2³ above is the localization result the paper leads with.
