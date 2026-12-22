# Prior-art positioning: three neighbours of the theory

No new experiment. The facts about each paper were checked on arXiv on 21 Dec 2026 against its abstract and, for Gao
et al. and Xu, a read of the HTML full text that was only partly verbatim. Where a statement below rests on the
partial read rather than the abstract, it says so. Our side refers to [`research/theory/propositions.md`](../../research/theory/propositions.md).

**Gao, Cai, Liu, Zhu and Che, "Newer Is Not Always Better: The Joint Role of AdamW Moment Histories"
([arXiv 2612.11735v2](https://arxiv.org/abs/2612.11735), v2 of 9 Dec 2026).** They ask which AdamW moment can be
dropped from a checkpoint and rebuilt. Their answer is the first moment, explained by *history coverage*: m stays
bounded by √v only while every gradient in m is also represented in v. In the full text (partial read) the bound is
m² ≤ C v, from a weighted Cauchy–Schwarz inequality, with C = (1−β1)²/((1−β2)(1−q)). The recovery rule REBUILD_M
keeps v and rebuilds m, starting it from zero. A spike gradient enters m and v in the same step, so it is covered,
and the bound holds throughout its echo. Our damper q_j = (1 + x β2^j)^(−1/2) is that coverage bound written for one
exogenous impulse of dose x: it is the factor by which v's copy of the spike shrinks m's copy j steps later, and Prop
3's ceiling D is the large-dose limit of its sum over the echo. What their work does not have, and ours adds: (i) the exogenous-impulse kernel
(Prop 1), which predicts, at each dose, how much of the damage undoing v exposes; (ii) the blind step (Prop 2), where
the spike stops being visible in |m|/√v while its displacement remains; (iii) a repair that keeps the bound rather
than rebuilding m. The paired shrink m' = m√(v'/v) (Prop 4) keeps m's direction and keeps |m|/√v where it was.
REBUILD_M's m = 0 also satisfies the bound but discards the clean part of m too.

**Bai et al., "Adaptive Preconditioners Trigger Loss Spikes in Adam" (ICML 2026,
[arXiv 2506.04805](https://arxiv.org/abs/2506.04805)).** Their mechanism is how spikes *form*: v_t fails to track the
instantaneous g_t², so the preconditioner keeps shrinking while gradients rise, and the step is no longer stable.
They propose a predictor of spikes from gradient-directional curvature, not a repair. Our protective-v result is the
complementary failure mode *after* a spike. Once the spike is in v, v is coupled to it, and that coupling protects:
removing v after the spike lets m's echo pass undamped, so undo-v alone makes the damage larger. In prereg-v2 (seed 0,
[`docs/prereg_v2_results.md`](../prereg_v2_results.md)) this pattern was large and consistent at c ≥ 10. In Prop 1
it is π > 0, the share of the moment damage that v absorbs. Decoupling before the spike forms it; coupling after the
spike limits it. So a post-spike repair that resets v alone discards the coupling whose absence, in Bai et al.'s account, lets the
spike form.

**Xu, "Stored in Optimizer State, Valued by Later Training: A Causal Account of Subliminal Trait Transfer"
([arXiv 2608.20442](https://arxiv.org/abs/2608.20442), Aug 2026).** Xu's *state surgery* transplants, resets and
rescues optimizer state, and finds the first moment to be a causal carrier with the parameters unchanged at the cut.
An exact *transport–valuation identity* separates how far the source perturbation propagates (transport) from the
value that later training and the readout give it (valuation). Our module-level 2³ factorial (Prop 5;
[`docs/research/spec_module_2x3.md`](../research/spec_module_2x3.md)) is a bitwise, optimizer-state-specific
instance of the same question, framed as causal mediation. The treatment is the spike. The mediators are the spiked
moments of three module groups, crossed with clean ones in all eight combinations, on bitwise-identical weights and
data. The outcome is the loss. The Shapley shares of Prop 5.2 split the total effect over the mediators exactly.
**Xu does not use the word "mediation"; that framing is ours.** The differences are these: we act on a training
spike, not on trait transfer; we cross both moments by module, not the first moment alone; and the identical replay
makes every contrast a paired difference with no data-order noise; only the chaos floor σ_chaos remains. Xu's identity is a decomposition along the time
path; ours is a decomposition across state components at one cut. They are complementary, and neither implies the
other.
