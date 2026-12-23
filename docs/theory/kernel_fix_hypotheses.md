# Prop 1 kernel: six hypotheses for the aggregate miss (22 Dec 2026)

Zero GPU. Committed prereg-v3 logs only: 64 seed-cells over 16 cell configurations. The code is
`research/theory/kernel_fix.py`. Its CPU test (`research/tests/test_kernel_fix.py::test_on_the_committed_prereg_v3_logs`)
prints the tables below into the CI log of PR #78. The base is PR #77's rule: piecewise-constant (pc) bins through the
logged quantiles, weighted by the modelled |u|. It under-predicts π in 63 of 64 seed-cells. The measured π averages
0.901 over the 64.

The test of any fix: does it remove the one-sided miss, without a parameter fitted to these 64 cells?

| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| 1 | ε floor | **Refuted** | It moves π the wrong way. With ρ = ε/√v̂, q_j^ε = (1+ρ)/(√(1+xβ2^j)+ρ), and π falls as ρ rises. ρ = 0.3, 1 and 3 give mean shifts of −0.021, −0.056 and −0.119. π_agg is at or below base in 64 of 64 at each ρ. Under-predicts in 63, 63 and 64 of 64 |
| 2 | Bias correction | **Refuted** | Shift from base −0.0005 to +0.0000. v's fill factor r = (1−β2^t)/(1−β2^(t+j)) is ≈ 1 for β2 = 0.95 at t ≥ 1000; it matters only for β2 = 0.999, and there it lowers π. m̂'s factor is ≈ 1. Under-predicts in 63 of 64 |
| 3 | count vs \|u\| weighting | **Refuted** as a rescue. The weight is where the gap lives, but the right weight is **not identified** by the logs | Count is worse: under in 64 of 64, mean residual (measured − predicted) +0.292 (pc), +0.278 (log-normal). \|u\| is the base: +0.169 (pc), +0.165 (ln). Weighting by x (flat curvature) overshoots: under in 0 of 64, residual −0.098 (pc), −0.090 (ln). π_agg(count) ≤ π measured ≤ π_agg(x) in 64 of 64. See below |
| 4 | Bins B ∈ {3, 5, 7, 10, 20}; pc vs log-normal | **Refuted** (converged) | pc with \|u\|: mean π 0.722, 0.728, 0.731, 0.731, 0.731; under in 63 of 64 at every B. Log-normal: 0.735 to 0.737; under in 59–60 of 64. Count: pc 0.601–0.607, ln 0.623–0.630. The binning has converged by B = 7, and the two shapes agree within 0.006–0.014 |
| 5 | Cross-coordinate / Hessian coupling | **Untestable** with these logs. The one proxy the logs allow is null | Screen: Pearson r(base residual, cos(g, m)) = +0.053 over 64 seed-cells, with cos(g, m) from −0.179 to +0.143. cos(g, m) is a weak proxy: it sees alignment of the gradient with momentum, not off-diagonal curvature. Analytic: once H couples coordinates, π has no bound at all (below) |
| 6 | Direct-output proxy | **Supported**: the kernel holds per coordinate, so the miss is in the displacement → loss map | X4 echo (`results/mi300x_2026-12-19/rml/x4_inj*/`, MI300X, seed 1, one tensor, z = 2, 6, 10, 30). Measured / predicted displacement: none arm 0.986, 0.994, 0.993, 0.994 (spike at 1000) and 0.978, 0.988, 0.989, 0.992 (at 1800). The undo-v arm: 1.007, 1.007, 1.007, 1.005 and 0.998, 0.998, 0.997, 0.995. All within 2.2% |

## Hypothesis 3 in detail: a fitted weight exponent is diagnostic only

Weighting by w = x^α with α between 0 (count) and 1 (x) can match each seed-cell. The α* that matches π exactly is found
in 64 of 64 (pc). Its median is 0.177, its 10–90% range is 0.111 to 0.307, and it runs from 0.018 to 0.441. With
log-normal bins it is found in 63 of 64, median 0.199. That is **one parameter fitted to these cells**, which the
mission bans. Even read as a diagnostic it does not transfer. Fitted on 15 configurations and applied to the 16th
(leave one cell out), it meets L-a (mean gap ≤ 0.15) in 14 of 16. But the cell mean lands within 2 SE of the measured
mean in only 2 of 16, and E2 0.999 misses by 0.350 (c = 10) and 0.171 (c = 30). So α is not a constant of the system.

Why the weight is not identified: under a diagonal quadratic loss, coordinate i weighs h_i x_i. h_i is its curvature,
which was not logged. If h ∝ x^(α−1), the weight is x^α. The logs fix the marginal of x and nothing about h.

## Hypothesis 5 in detail: coupling makes the kernel bound nothing

With a diagonal H, π_agg is a convex combination of the π(x_i), so it lies in [0, 1]. With a PSD H that couples
coordinates, π = 1 − (Y_none − Y_mv)/(Y_v − Y_mv) is a ratio of two quadratic forms in different displacement
vectors. Take H = I − (1−ε) n nᵀ with n ∝ z. Then Y_v − Y_mv → 0 while the numerator stays nonzero, so π leaves
[0, 1]. `test_kernel_novel.py::test_coupled_curvature_lets_pi_leave_the_unit_interval` builds this case with two
coordinates: a diagonal H gives π in [0, 1], and the coupled H (ε = 10⁻⁶) gives π outside it. The measured π lies in
0.70–0.98, inside [0, 1]. That is consistent with a nearly diagonal H at the scale that matters, but it does not
prove it.

## Minimal logging that would answer what the logs cannot

All of it is read-only, at the spike step, inside the 2×2 arms that already run:

1. **For the weight (H3):** the dose meter's quantiles of x weighted by a curvature estimate, as well as unweighted.
   One Hutchinson estimate of diag(H) per hit tensor serves (≈ 10–30 HVPs per spike [estimate]). Lacking that, log
   quantiles weighted by G² (Fisher) and by 1 over **all** coordinates, so that x̄ and the quantiles describe the same
   distribution. Today x̄ is |u|-weighted over all coordinates in hit tensors, and the quantiles are unweighted over hit
   coordinates only.
2. **For coupling (H5):** with δ_a the weight displacement of arm a against B*, log δ_aᵀHδ_b for a, b ∈ {none, v,
   m+v}: three HVPs give all six inner products. Also log the diagonal part Σ_i H_ii δ_{a,i}δ_{b,i}, from item 1's diag(H). The
   off-diagonal share of each quadratic form is then measured, not assumed.
