# Prop 1 kernel: three zero-parameter routes from the logged quantiles to the aggregate (22 Dec 2026)

Zero GPU, committed prereg-v3 logs, 64 seed-cells. The code is `research/theory/kernel_novel.py`. Its CPU test
(`research/tests/test_kernel_novel.py::test_on_the_committed_prereg_v3_logs`) prints every number below into the CI
log of PR #78. No method has a parameter fitted to these cells, a tuning knob or a scale constant.

**Verdict: none of the three rescues Prop 1's aggregate.** The certified bracket with a fixed weight misses the measured
π. Maximum entropy misses it in one direction. The hull, over any weight, always contains it, and is too wide to say
anything.

## 0. Common set-up

Per coordinate, the kernel gives N(x) = A_none² − A_mv² and D(x) = A_v² − A_mv² = K(K + 2A_mv) > 0, with
K = β1 − β1^(h+1), so π(x) = 1 − N/D (`kernel_fix.terms`; `nd` vectorises it). Under a diagonal quadratic loss with
loss weight w, the aggregate is

  π_agg = 1 − E[wN] / E[wD] = Σ_i ω_i π(x_i) / Σ_i ω_i,  ω_i = w_i D(x_i) ≥ 0.

The weights tried are count (w = 1), PR #77's modelled |u|, and x (flat curvature). What the logs fix, assumed here:
10% of hit coordinates have x in [0, q10], 40% in [q10, q50], 40% in [q50, q90] and 10% above q90. Optionally also
E[x] = x̄. **That mean constraint is mis-specified, and it is applied only because the mission asks for it.** The dose
meter logs x̄ as Σ|u|x / Σ|u| over all coordinates of the hit tensors, while the quantiles are unweighted over hit
coordinates. So x̄ is not the mean of the distribution the quantiles describe. In s1 inj1000 at c = 10, x̄ ≈ 1.74×10⁵
against q90 = 2.26×10⁴.

π(x) rises with x in all 16 cell configurations on the grid (checked in the test and in the printed table).

## 1. Certified bracket over every dose law with the logged quantiles (Chebyshev–Markov–Krein type)

**Assumptions:** a diagonal loss Hessian, the weight family fixed, and the quantile constraints. Optionally the mean.

**Derivation.** π_agg = 1 − R, where R = E[wN]/E[wD] is a ratio of two linear functionals of the dose law μ. By
Dinkelbach, R_min = t* solves inf_μ E_μ[w(N − tD)] = 0, and that infimum is monotone in t. The quantile constraints act
on separate intervals, so the inf splits: inf_μ = Σ_k p_k min over x in I_k of w(N − tD)(x). The extreme laws are point
masses, one per interval (the Krein–Markov extreme points). R_max is the same with the sign flipped. With the mean
pinned too, the inf is the Lagrange dual max over λ of Σ_k p_k min over I_k of [w(N − tD) + λx] − λx̄, which is concave
in λ and found by bisection. Evaluation is exact on a 0.02-decade grid from 10⁻¹² to 10³⁰, with 10³⁰ standing for ∞.
The output is the bracket [π_min, π_max] = [1 − R_max, 1 − R_min].

**Test (64 seed-cells):**

| Weight | Constraint | Contains π measured | Mean [lo, hi] | Mean width | Measured below / above |
|---|---|---|---|---|---|
| count | quantiles | 10 of 64 | [0.397, 0.796] | 0.399 | 0 / 54 |
| count | + mean x̄ | 10 of 64 | [0.397, 0.796] | 0.399 | 0 / 54 |
| \|u\| | quantiles | 25 of 64 | [0.535, 0.885] | 0.350 | 0 / 39 |
| \|u\| | + mean x̄ | 25 of 64 | [0.535, 0.885] | 0.350 | 0 / 39 |
| x | quantiles | 3 of 64 | [0.991, 1.000] | 0.009 | 61 / 0 |
| x | + mean x̄ | 0 of 64 | [1.000, 1.000] | 0.000 | 64 / 0 |

Sanity checks: the pc point of PR #77 lies inside its quantile bracket in 64 of 64. In the printed rows, the mean
bracket never widens the quantile bracket (the CPU test asserts this on its fixture). The mean adds nothing for count and |u|. This matches the theory: for a bounded integrand,
a mean constraint cannot raise the inf, since a vanishing mass far out satisfies it. For x it pins the bracket at 1.

**Verdict: refuted.** A certified interval has to contain the truth. With count it contains it in 10 of 64, with |u|
in 25, with x in 0–3, and the misses are one-sided. So the measured aggregate is not the kernel under any one of these
weights and any dose law with the logged quantiles. Taking the union over weights between count and x gives
[lo_count, hi_x], which contains π measured in 64 of 64 (below lo_count in 0, above hi_x in 0). But its mean width is
0.603 [from the means above, 1.000 − 0.397], against a measured range of 0.70–0.98. Assuming the weight lies between
count and x is also a modelling choice, not first principles.

## 2. Maximum-entropy dose law

**Assumptions:** a diagonal Hessian; the quantiles and E[x] = x̄ (mis-specified, as §0 says); Shannon entropy on
Lebesgue measure on (0, ∞).

**Derivation.** Maximise −∫p ln p subject to the four interval masses and ∫x p = x̄. Stationarity gives
p(x) = exp(c_k + λx) on interval k, with one common λ. Each interval's c_k is set by its mass, and λ < 0 by the mean
(bisection on ln(−λ)). With the quantiles alone the top interval [q90, ∞) has no normalisable max-ent density, so the
mean is what makes the method exist. Note that PR #77's pc rule, log-uniform within each interval, is the max-ent law
for the scale-invariant measure dx/x on the bounded intervals. π_agg is evaluated on 1,000 equal-probability points
per interval.

**Test:**

| Weight | Under-predicts | Mean residual (meas − pred) | Mean shift vs pc | vs log-normal |
|---|---|---|---|---|
| count | 59 of 64 | +0.153 | +0.139 | +0.124 |
| \|u\| | 52 of 64 | +0.064 | +0.105 | +0.101 |
| x | 0 of 64 | −0.099 | +0.000 | +0.009 |

**Verdict: refuted.** |u| comes closest, but its errors fall on one side in 52 of 64. Symmetric noise would put 32 ± 4
there. It also leans on a mean constraint whose x̄ is the wrong statistic.

## 3. Comonotonic / Fréchet–Hoeffding hull (curvature-free)

**Assumptions:** a diagonal Hessian; nothing about the weight. Any per-coordinate curvature h_i ≥ 0 is allowed.

**Derivation.** π_agg = Σ ω_i π(x_i) / Σ ω_i with ω_i ≥ 0 free, because the weight's marginal is unknown and so is its
coupling with x. The Fréchet–Hoeffding extremes put all the weight at one end of the dose range, so the reachable set
is the convex hull of the π(x_i) present. Since π rises with x, that hull contains [π(q10), π(q90)]. The test reports
this inner interval; the true hull, which includes the tails, is wider. With a coupled H there is no bound at all
(`kernel_fix_hypotheses.md`, H5).

**Test:** π measured lies in [π(q10), π(q90)] in 64 of 64, with a mean interval of [0.047, 0.997].

**Verdict: holds, but says nothing.** It contains the truth because it allows almost everything. Width ≈ 0.95.

## What the three methods show together

Measured π sits above every count and |u| prediction and below every x prediction, in every way the logged quantiles
allow. The kernel is right per coordinate (X4, within 2.2%). The aggregate depends on a loss weight, h_i x_i, that the
logs do not identify. So the logs cannot settle Prop 1's aggregate claim with any zero-parameter method. That is a
statement about the data, not a failure of a method; no rescue is claimed.
