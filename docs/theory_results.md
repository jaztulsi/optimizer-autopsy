# Theory results note

The five propositions are in [`research/theory/propositions.md`](../research/theory/propositions.md). This note says
what has and has not been run.

| Item | State |
|---|---|
| Kernel scoring on the prereg-v3 dose arms (`research/theory/fit_kernel.py`) | run 22 Dec on a Kaggle CPU kernel from commit b0bcb4f; fails the frozen rule, but the test averaged the dose, so it is **inconclusive** (below) |
| CPU tests (`research/tests/test_fit_kernel.py`) | **not run** (they run in CI once the branch has a PR) |
| R-F2's frozen check against torch AdamW (`research/tests/test_coupling.py`) | on main since PR #37; passes in CI |
| Module-level 2³ factorial (Prop 5) | spec'd in [`docs/research/spec_module_2x3.md`](research/spec_module_2x3.md) (τ = 0, Kaggle T4); **not run** |
| Proof and prior-art review (Research Agent, 22 Dec) | done; the proofs hold, wording fixes applied |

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
