# Prop 1 kernel: recommendation (22 Dec 2026)

**Option B, honest placement.** Not written into `docs/theory_results.md` or the paper draft; that waits for Jasraj's
approval.

## Why not Option A

Option A needs a zero-parameter correction or bracket that works. None does:

- **Literature:** no published correction can be tested with (x̄, q10, q50, q90). Every cross-coordinate term found
  needs per-coordinate pairs, Hessian products or adjoint weights (`kernel_literature_fix.md`).
- **Hypotheses (`kernel_fix_hypotheses.md`):**
  - ε floor: refuted (it moves π the wrong way).
  - Bias correction: refuted (shift ≤ 0.0005).
  - count vs |u|: refuted, and the weight is not identified.
  - Bins: refuted (converged by B = 7).
  - Coupling: untestable, and its one proxy is null (r = +0.053).
  - Direct output: supported per coordinate (X4 within 2.2%).
- **Zero-parameter methods (`kernel_novel_methods.md`):**
  - The certified bracket contains π measured in 10 (count), 25 (|u|) and 0–3 (x) of 64, and misses on one side.
  - Maximum entropy under-predicts in 52 of 64 at best (|u|, +0.064).
  - The curvature-free hull contains 64 of 64 at width ≈ 0.95, which carries no information.
- A weight exponent fitted per cell would match, but it is a fitted parameter (banned), and it does not transfer
  across cells (leave one cell out: within 2 SE in 2 of 16).

So no residual is "within noise" under a zero-parameter rule. The misses are one-sided, far from the 32 ± 4 split that
noise would give.

## Option B: what Prop 1 is

**Prop 1 is a local, per-coordinate lemma.** For one coordinate hit with dose x, under the diagonal (per-coordinate)
dynamics, the kernel gives the displacement under each arm and the protection share π(x). That is confirmed directly:
X4's measured / predicted displacement is 0.978–0.994 (none arm) and 0.995–1.007 (undo-v arm) at z = 2–30, both spike
steps, MI300X seed 1.

**What it does not give is the loss-level aggregate.** Going from displacements to held-out loss takes a curvature
weight h_i x_i per coordinate, and, once H couples coordinates, the off-diagonal terms too. The logs do not identify
the weight. With coupling, π has no bound at all. That is the "aggregate coupling gap". It is a property of the
displacement → loss map, not an error in the kernel.

**What carries the theory instead:**

- Props 2–5, as framed in `docs/theory_results.md` (22 Dec):
  - blind-step invariance;
  - the ceiling, indirect via X4;
  - paired shrink, whose proof holds;
  - the module 2³, pending.
- The confirmed protective-v law (C-2 in `docs/SUMMARY.md`): at c ≥ 10, undoing v alone is 2.2× to 24× worse than doing
  nothing, in 6 of 6.

None of these needs the aggregate weight. Prop 1 stays in, as the lemma that explains *why* v protects: per
coordinate, inflated v shrinks the spike's echo. The paper does not narrow.

## How the gap motivates paired shrink over kernel-computed optimal control

An optimal-control repair would use the kernel to compute, per coordinate, how much of m and v to undo so as to
minimise the predicted loss. That needs exactly the map this work shows cannot be identified: the loss weight h_i x_i
and the cross-coordinate terms. A controller built on the kernel would be optimising an objective that is not
identified, and with coupling the objective has no bound.

Paired shrink, m' = m·min(1, √(v'/v)) after undoing v, needs none of that. It is scale-equivariant: under a per-coordinate
rescaling of the gradient, m and √v scale together, so the ratio m/√v, which is the update, keeps its form. The repair
depends on no curvature weight and on no aggregation rule, so the gap cannot hurt it. Its proof holds (Prop 4). In the
12-20 exploratory run, end damage was 0.003–0.012, against 0.178–0.816 for undoing v alone and 0.021–0.034 for doing
nothing, at seeds 1–3, c = 30, steps 1000 and 1800 (`docs/SUMMARY.md` §6). That is exploratory, on three seeds, and
undoing m+v was still slightly better (−0.001 to 0.006).

So the gap is the reason to prefer an invariant repair. The per-coordinate law says what to protect: keep m and v
consistent. The invariance makes the repair safe without the aggregate that the data cannot give.

## If the aggregate claim is wanted later

It needs new logging, not new theory (`kernel_fix_hypotheses.md`, last section). Read-only at the spike step:

- dose quantiles weighted by a Hutchinson diag(H), plus x̄ on the same support as the quantiles;
- the six inner products δ_aᵀHδ_b over the three arms, from three HVPs.

Then a zero-parameter test of the aggregate exists. Until then, the aggregate claim is out of scope.
