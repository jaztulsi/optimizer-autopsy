# The Afterlife of a Loss Spike — draft of the results-independent sections

Draft v0, 2026-12-10; revised 2026-12-22 for the Reviewer's PR #59 points. Covers the introduction, related work,
setup (Sections 4 to 6 are placeholders). prereg-v3 has now been scored (MI300X, seeds 1–7, `docs/prereg_v3_results.md`); every measured
number here comes from that note, `docs/prereg_v3.md` or `docs/prereg_v2_results.md`, and losses are in nats. `{cite:key}` is a key in `master-research/references.bib`. `[Prop N, theory
branch]` marks a statement that waits for a proposition not yet written; it is not asserted here. Results come
from MI300X and Kaggle T4 (CUDA, `docs/research/kaggle_11m_results.md`), reported separately and never pooled.

---

## 1 Introduction

Loss spikes are a routine hazard of large-scale language-model pretraining. Clipping the gradient
{cite:kumar2025zclip} {cite:wang2026adagc} and skipping the batch act at the spike step. Resetting the optimizer's
moments {cite:huang2025spam} and rolling back to a checkpoint to replay with different data {cite:zhong2024swift}
act after it, but they erase or rewind the whole state rather than remove the spike's own contribution. None of them
asks which part of the lasting damage the optimizer's memory writes after the bad update.

Adam does not forget a spike at the spike step. Its first moment m keeps pushing in the spike's direction for about
1/(1−β1) steps (an *echo*), and its second moment v stays inflated for about 1/(1−β2) steps, which shrinks every
later update on the affected coordinates (a *stall*). Both channels act after the spike, so part of the lasting
damage may be written by the optimizer's memory of the spike rather than by the spike itself. If so, a step-time
rule can miss it, and a repair applied after the spike can still reach it.

We ask **who writes a spike's lasting damage**: the spike step, the m-echo, or the v-stall. Answering this needs a
counterfactual: the same run, on the same data in the same order, without the spike. We build a fork harness in
which two copies of a training run are bitwise identical until an intervention, so any difference in held-out loss
is caused by the intervention and not by floating-point nondeterminism. On this harness we undo the spike's
remaining contribution to m, to v, or to both, right after the spike (lag τ = 0), keeping the weights. The undo is
an oracle: we log what the spiked gradient wrote into each moment beyond what the clean gradient of the same batch
slot would have written, and subtract the part that has not yet decayed. It is exact in real arithmetic, given that
clean gradient; §3.3 lists where the implementation departs from that. Comparing the four arms (none, undo-m,
undo-v, undo-m+v) splits the lasting damage into the spike step's direct effect, the m channel, the v channel and
their interaction.

**Contributions.**
1. **An instrument.** A bitwise-deterministic counterfactual fork harness for optimizer state, with a
   data-aligned clean twin and a determinism gate checked through spike windows, in-process and across processes.
   The gate has passed on NVIDIA (CUDA) and AMD MI300X GPUs, each checked on its own; results come from one MI300X
   and Kaggle T4 GPUs, reported separately and never pooled. A placebo floor of one-ulp perturbations measures
   numerical chaos, and a data-order spread measures ordinary run-to-run variation (§3.2).
2. **A decomposition.** A causal, time-resolved split of loss-spike damage into direct, m-echo and v-stall parts,
   with an exact interaction term, tested against predictions fixed in a tagged preregistration before the runs.
3. **Repairs scored against that decomposition.** A reversible moment log (RML) that removes a spike's surviving
   contribution from Adam's moments after the fact, compared at the real spike with skipping, moment resets,
   rollback, SPAM, ZClip and AdaGC on the same spikes. A selective operator that edits only localized coordinates
   (§5.3) is planned and has not run.

Main finding (prereg-v3, seven seeds, all five primary predictions pass): at a realistic dose, a single injected
spike leaves no lasting damage (+0.0004 nats, 95% interval inside ±0.01), and no repair clearly helps (the largest
mean gain is 0.0014 nats). At planted doses 10 and 30 times larger, the damage the spike writes into v cancels more
than half of the damage it writes into m (π(10) − 0.5 = +0.304), so undoing v alone is worse than doing nothing,
while undoing both removes nearly all of it. [Prop 1, theory branch: zero-parameter prediction of π.]

## 2 Related work

**Loss spikes and their mechanism.** Wortsman et al. {cite:wortsman2023stable} link spikes to a stale second moment
that under-preconditions a coordinate after a quiet period. Bai et al. {cite:bai2026adaptive} trace spikes to the
adaptive preconditioner driving the preconditioned sharpness past its stability bound; Cohen et al.
{cite:cohen2022adaptiveeos} describe the edge of stability for adaptive methods, and Tang et al.
{cite:tang2026phasediagram} map Adam's stability phases in β. These works explain how a spike *starts*. We study
what the optimizer's state does *after* it.

**Spike mitigation.** ZClip {cite:kumar2025zclip} and AdaGC {cite:wang2026adagc} adapt the clipping threshold;
SPAM {cite:huang2025spam} clips spiked gradient entries and periodically resets the moments; SWIFT
{cite:zhong2024swift} recovers from failures by rolling back. A concurrent study {cite:anon2026adamwspikes} captures
state at spike onset and shows that limiting a few coordinates beats global shrinking at equal norm, which is prior
art for the selectivity premise of our repair. Clipping and skipping act at the spike step; resets and rollback act
after it but on the whole state. We measure what such rules leave behind.

**Adam's moments as carriers of history.** Patitucci and Mokhtari {cite:patitucci2026mvngrad} derive the response of
m and v to a single gradient spike. Biswas {cite:biswas2026protected} shows in a toy setting that the second
moment protects recent training and that clearing excess v on the affected rows acts like a full reset. Xu
{cite:xu2026stored} and Guo {cite:guo2026delayed} transplant or delay optimizer state and find effects that the
weights alone do not explain. Gao et al. {cite:gao2026newer} study m and v histories when restoring OLMo-2 1B and
7B checkpoints and find that a newer m paired with an older v can make recovery much worse; we find a related
protective role for v, but for a spike-poisoned state inside one run rather than for mismatched checkpoint
histories. Ibrahim et al. {cite:ibrahim2024continual} report that inherited moments decay quickly after a
dataset switch, which is the null our decomposition must beat. Liu and Li {cite:liu2026finitehorizon} use paired
forks to study how minibatch perturbations propagate through AdamW in output time; we measure when lasting damage is
*written*, in mediator time, with an oracle undo instead of linearization.

**Counterfactual replay.** Pythia {cite:biderman2023pythia} resumes from released checkpoints and optimizer states on
the same data with an intervention, the precedent for a data-aligned clean twin. Deterministic training stacks
{cite:aithal2026megatrondet} make bitwise replay possible. Our contribution is not determinism; it is the use of
bitwise forks to edit stored moments on injected spikes and read the effect causally. Natural spikes are not yet
studied.

*Every component above has precedent; what we claim is the study and its finding (PLAN_V8 §5).*

## 3 Setup

### 3.1 State, branches and damage
Adam's state at step t is Θ_t = (w_t, m_t, v_t, k_t), with k the step counter used for bias correction. A spike
event occupies the step window W = [s0, s1). The spiked branch B0 trains through W; the clean twin B\* reads exactly
the same data slots in the same order but without the spike (never "skip to the next batch", which would shift the
data stream). Damage on branch X at horizon h is

  Δ_X(h) = L_val(X, s1 + h) − L_val(B\*, s1 + h),

on a fixed held-out token set disjoint from every training and probe batch. The primary horizon is the end of the
run.

### 3.2 The fork harness and its gate
A run is forked from a snapshot that stores (w, m, v, k) in fp32, keyed by parameter name (tied embedding weights
once), plus the RNG state. Each fork replays from the snapshot with an optional intervention. Before any effect is
read, two no-op forks of the same snapshot must agree bitwise at every step (Δ = 0); the gate runs through spike
windows, within one process and across processes. Because training is chaotic, a fork that differs by one ulp can
still diverge. We therefore run K placebo forks, each with a one-ulp perturbation; their spread is the chaos floor.
Every effect is reported in nats. The chaos floor is tiny (median SD 2.3×10⁻⁸ nats in prereg-v3; 3×10⁻⁸ to 10⁻⁴
in prereg-v2), so clearing it says only that an effect is not numerical noise. The ruler for "large" is ordinary
data-order variation: forks that read the same text in shuffled orders end with SD 0.0047 nats (prereg-v2, seed 0,
step 1800 only). Where we give an effect in σ, σ is this data-order SD, and the nats are given beside it.

### 3.3 Reversible moment log (RML)
During the window, a hook records for each parameter what the spiked gradient g_s wrote into each moment beyond the
clean gradient g\*_s:

  δm_s = g_s − g\*_s,  δv_s = g_s² − g\*_s².

For data spikes, g\*_s is the clean batch of the same data slot at the same weights, computed inside the hook
without touching model or optimizer state. At the top of a step t1 ≥ s1, the undo subtracts the part still alive:

  m ← m − Σ_s (1−β1) β1^(t1−1−s) δm_s,  v ← max(0, v − Σ_s (1−β2) β2^(t1−1−s) δv_s).

Weights and the step counter are left alone. In real arithmetic, and given g\*, the result is the moments Adam
would hold had it seen g\* instead of g during the window, given the gradients actually seen afterwards. The
implementation departs from that in three ways: v is clamped at zero; the subtraction is done in fp64 and rounded
back to fp32; and for a window longer than one step, g\* is taken at the spiked run's weights, not the clean twin's.
Because it needs the clean gradient, the undo is an oracle for measurement, not a deployable repair. Undoing at lag
τ = t1 − s1 keeps the damage the memory wrote within τ steps and removes the rest; the preregistered undo arms use
τ = 0, and the remedy battery runs RML at τ = 3.

### 3.4 Decomposition
With Y(arm) the end-of-run damage of each undo arm at τ = 0,

  D = Y(undo-m+v),  E_m = Y(undo-v) − Y(undo-m+v),  E_v = Y(undo-m) − Y(undo-m+v),
  I = Y(none) − Y(undo-v) − Y(undo-m) + Y(undo-m+v),

so Y(none) = D + E_m + E_v + I exactly. D is the direct effect of the spike step's own update; E_m and E_v are the
damage carried by each memory channel; I is their interaction. The protection share π = −I/E_m measures how much of
the m-echo's damage the inflated v cancels. A sweep over τ would give the damage written by the memory as a
function of lag; it is not part of the preregistration and any such sweep is exploratory.

### 3.5 Model, data and optimization
**Model and data.** A nanoGPT model with 3 layers, 6 heads, embedding width 192 and context 256 (about 11M
parameters, most in the GPT-2 vocabulary embedding, tied with the output layer), trained on TinyStories at a pinned
dataset revision, about 100M tokens. The training text is read in order, not shuffled. The last 0.5% of tokens is
held out for evaluation and never trained on.

**Optimization.** AdamW, learning rate 3×10⁻⁴ (constant), β = (0.9, 0.95), ε = 10⁻⁸, weight decay 0.1, global
gradient clipping at 1.0, batch 64, 2,000 optimizer steps. Because of the clip, the real spike (c = 1) reaches
Adam already clipped to norm 1.0.

**Hardware and determinism.** Results come from one AMD MI300X and Kaggle T4 (NVIDIA CUDA)
GPUs, reported separately and never pooled. All runs use deterministic kernels; the bitwise gate is re-checked on every
changed training loop before its runs count. The MI300X compute budget is 20 GPU-hours.

### 3.6 Statistics
**Statistics.** The confirmatory runs use seeds 1–7. Seed 0 was run first, under an earlier preregistration
(`prereg-v2`), and gave the outcome "no lasting damage at realistic dose"; the new hypotheses were written after
looking at it, so seed 0 is excluded from every test. Each hypothesis has a direction and threshold fixed in the
tagged preregistration (`prereg-v3`) before the runs. Per-seed statistics are tested with a one-sided exact
sign-flip test at α = 0.025. With seven seeds the smallest attainable p is 1/128; with five it would be 1/32, which
cannot pass, which is why the preregistration fixed seven. Hypotheses are tested in a fixed order within two
families, stopping at the first failure. A seed is excluded only if its Δ = 0 gate fails or its clean run ends more
than 0.3 nats above seed 0's (2.833); no seed was excluded. K = 8 placebo forks per injection step and seed give the
chaos floor.

## 4 Theory (placeholder for Jasraj)
No prose here: Jasraj writes it. Each line names the allowed claim and its source.
- [Prop 1, spike kernel: per-coordinate lemma only, no aggregate loss claim. Source: docs/theory_results.md, "Paper framing" row 1 and "Kernel-fix research" section; research/theory/propositions.md]
- [Prop 2, blind step: invariance only (crossing does not move with spike size, one seed); exact step untestable; the intro must not say 8 to 13. Source: docs/theory_results.md, "Prop 2" section]
- [Prop 3, ceiling: confirmed directly, 7/7 seeds, echo / D_eff 0.970 to 0.999, CUDA T4 only. Source: docs/theory_results.md, "Prop 3" and "Module-level 2³" sections; Fig 3, Table 4]
- [Prop 4, paired shrink: lemma and mechanism check with a log-based v target; not a method to deploy; m' = m√(v'/v) pre-exists (C-DQN PopArt_rescale). Source: docs/theory_results.md, "Paper framing" row 4]
- [Prop 5, module 2³: tested and supported. Source: docs/theory_results.md, "Module-level 2³" section; Fig 2, Table 2]

## 5 Experiments

### 5.1 Spikes and arms
**Spikes.** The main spike source is `corrupt_batch`: the batch at the injection step is replaced by corrupted
tokens for one step. At dose c = 1 the arm is that real spike; at c ∈ {10, 30} the spike's extra gradient (after
the clip) is planted with its direction fixed and its amplitude scaled by c. Spikes are injected at steps 1,000 and
1,800.
Planted v inflations with exact ground truth are used to check the localizer.

**Arms.** At each dose, none / undo-m / undo-v / undo-m+v at τ = 0 and a global cooldown arm. A remedy battery at
c = 1 compares RML at lag 3 with skipping the spike batch (plus a tighter clip), skipping the optimizer step (oracle-
and detector-timed), a one-time reset of m and v, a one-time reset of v alone, SPAM and its two halves (clip only,
reset only), ZClip, AdaGC and rollback. Baseline settings are reported as run.

**β regime.** On seeds 1–3: β2 ∈ {0.95, 0.99, 0.999} at β1 = 0.9, each read at the end of a run that ends one
v-memory (1/(1−β2) steps) after the spike; one more β2 = 0.99 arm injected at step 1,000, which ends ten memories
after it; and β1 ∈ {0.8, 0.95} at β2 = 0.95, injected at step 1,800 and read at the end of the run, also ten
memories later.

### 5.2 Results (placeholder for Jasraj)
No prose here. Figures and tables are built from committed results by research/analysis/figures.py (each number
carries its source file). CUDA and MI300X are never pooled.
- [Protective v: Fig 1, Table 1a (CUDA) and Table 1b (MI300X)]
- [Module 2³: Fig 2, Table 2]
- [Paired shrink against the baselines: Table 3]
- [Ceiling: Fig 3, Table 4]
- [Dose-response kernel, coarse-dose predicted against measured: Fig 4]
- [prereg-v3 confirmatory outcome and its deviations]

### 5.3 Localization and selective repair (appendix negative result)
[Status for Jasraj to write up: the C3 operator (PR #58) ran at c = 1 only, the wrong regime (the malignant regime
is c = 10 and 30); it is kept as an appendix negative result and not rerun. The localizer picked nothing, or
embeddings only; Bclamp is a negative control, not a fair baseline. The module-level 2³ (Section 4, Prop 5) is the
localization result the paper leads with. Source: docs/theory_results.md, "Coordinate-level localization goes to the
appendix". The description below is the method as built.]
A localizer scores groups of optimizer-state coordinates (a tensor, or a block of its rows) by how far v has drifted
from its pre-spike running average v̄, optionally weighted by the share of poisoned curvature directions of the
preconditioned Hessian, with thresholds taken from matched normal steps. It returns a fixed schema: each group's
tensor, rows, score, sign and channel, and the selected set. The repair operator edits m and/or v only on the
selected rows, with one of four edits:
- *reset*: set the moment to zero (the selective form of a global reset);
- *restore*: v ← v^(1−α) T^α toward a reference T (v̄ or a fresh g²);
- *clamp*: v ← clip(v, a·T, b·T), a band-clamp baseline that needs no localizer; if it matches the localized
  repair, the localizer adds nothing;
- *undo*: the RML subtraction restricted to the selected rows.
Overlapping groups are merged so each coordinate is edited once. With no localization, the same edits apply
globally, so selective and global repairs differ only in their mask.

## 6 Discussion (placeholder for Jasraj)
No prose here: Jasraj writes it.
- [Limits: one 11M model; CUDA (Kaggle T4) and MI300X reported apart, never pooled]
- [External validity: natural spikes in OPEN-1B (loader in PR #84; no run yet)]
- [The 124M scale step is a NeurIPS extension, not in this paper]

---

### Open items for the authors
- Write the abstract from the main-finding paragraph.
- Gao et al. {cite:gao2026newer}: the arXiv ID could not be confirmed, so the citation omits it (the bib entry, renamed
  from `anon2026newer`, now lists Gao, Cai, Liu, Zhu and Che; first names to add if a final version shows them).
  `aithal2026megatrondet` and `anon2026adamwspikes` still need their final venue or arXiv entries.
- §5.3 goes to the appendix as a negative result (Jasraj, 22 and 23 Dec): the C3 operator (PR #58) ran at c = 1
  only and is not rerun; the coordinate-level localizer result (AUROC 0.43–0.70) is negative. The intro (§1, item 3)
  still calls it planned and not run.
- Exploratory repairs (paired shrink, MI300X seeds 1–3) belong in the results section, labelled exploratory; its
  uniqueness claim waits for [Prop 4, theory branch].
- The setup's arm list must be checked against what actually ran (prereg-v3 deviations go in the results note).
