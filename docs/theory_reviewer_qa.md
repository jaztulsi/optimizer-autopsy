# Theory: reviewer questions and answers

Proofs: [`research/theory/propositions.md`](../research/theory/propositions.md). Run status:
[`theory_results.md`](theory_results.md).

**Q. Is this not just linear recursion?** The first line of Prop 1 is. What it buys is a prediction of the protection
share π and of R_v from β1, β2, the steps left and a logged dose, with no fitted parameter, written down before the
prereg-v3 runs. Whether it matches is not yet scored.

**Q. The model is open loop with constant v̄. Real training is neither.** Yes. Both are assumptions A1 and A2. The CPU
test matches the law against torch AdamW through the real undo hooks only for a gradient stream built to satisfy them.

**Q. π and R_v assume a quadratic loss and one dose for all coordinates.** Both are modelling steps, not theorems. The
dose is heavy-tailed (x̄ and the median differ by orders of magnitude in the one arm looked at), so evaluating at x̄ is
the weakest step. The scoring prints the 10% and 90% quantiles.

**Q. Is the 5.84η ceiling new?** No. It follows from Patitucci & Mokhtari 2026, Thm 3.3 (PLAN_V8 §5, K7). It also says
nothing by itself about loss.

**Q. Does x_c separate benign from malignant spikes?** Only for weight displacement, and it is a crossover of two
bounds, not a transition. Loss damage also depends on curvature. We do not claim it.

**Q. Is the blind step observed?** It was seen on one seed, unchecked (steps 9 and 13 against 8.4 predicted,
`MASTER_DISCOVERY_PLAN.md`). The proposition gives the asymptotic dominated-coordinate value.

**Q. Does C-DQN already do paired shrink?** The operation exists in the C-DQN authors' code. What was not found is its
use as a spike repair. Prop 4 is a short uniqueness fact, not a performance claim.

**Q. Does paired shrink beat undoing m and v?** No. Full undo is better and needs a gradient log. In the runs so far
paired shrink's target v also came from that log, so a log-free version is untested.

**Q. Why is "v is protective" not already known?** The mechanism (mismatched m and v) is credited to "Newer Is Not
Always Better" (PLAN_V8 §5). The review of the prior art for these five statements is not done yet.

**Q. Does determinism make the 2³ effects "significant"?** No. It makes them exactly reproducible. A contrast still has
to clear the 1-ulp chaos floor and replicate across seeds.

**Q. SPAM and ZClip already handle spikes. What does the theory say about them?** Clipping a spike to size c·z leaves
the echo Ψ(cz), which by Prop 3 stays near D while cz is well above D. That is a statement about displacement; how the
methods compare on loss is an empirical question, and the existing comparisons are within noise in one case. The
argument also ignores that global-norm clipping scales the clean gradient too, not only the spike.
