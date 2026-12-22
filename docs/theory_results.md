# Theory results note

The five propositions are in [`research/theory/propositions.md`](../research/theory/propositions.md). This note says
what has and has not been run.

| Item | State |
|---|---|
| Kernel scoring on the prereg-v3 dose arms (`research/theory/fit_kernel.py`) | **not run** |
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
