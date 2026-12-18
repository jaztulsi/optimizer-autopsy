# The Afterlife of a Loss Spike — draft of the results-independent sections

Draft v0, 2026-12-10. Covers the introduction, related work, method and setup, the parts PLAN_V8 §2.6 says can be
written before the GPU runs. **No result appears here.** Square brackets `[X]` mark numbers that come from the
preregistered runs; `{cite:key}` is a key in `master-research/references.bib` (verified entries only). Abstract and
results are written after prereg-v3 is scored, and both the main and the null framing (PLAN_V8 §2.6) stay in the
repo until then, so the result cannot steer the framing.

---

## 1 Introduction

Loss spikes are a routine hazard of large-scale language-model pretraining. The standard responses all act at or
before the spike step: clip the gradient {cite:kumar2025zclip} {cite:wang2026adagc}, skip the batch, reset the
optimizer's moments {cite:huang2025spam}, or roll back to a checkpoint and replay with different data
{cite:zhong2024swift}. Each of these assumes that the damage is done when the bad update is applied.

Adam does not forget a spike at the spike step. Its first moment m keeps pushing in the spike's direction for about
1/(1−β1) steps (an *echo*), and its second moment v stays inflated for about 1/(1−β2) steps, which shrinks every
later update on the affected coordinates (a *stall*). Both channels act after the spike, so part of the lasting
damage may be written by the optimizer's memory of the spike rather than by the spike itself. If so, a step-time
rule can miss it, and a repair applied after the spike can still reach it.

We ask **who writes a spike's lasting damage**: the spike step, the m-echo, or the v-stall. Answering this needs a
counterfactual: the same run, on the same data in the same order, without the spike. We build a fork harness in
which two copies of a training run are bitwise identical until an intervention, so any difference in held-out loss
is caused by the intervention and not by floating-point nondeterminism. On this harness we undo the spike's
remaining contribution to m, to v, or to both, at increasing lags after the spike, keeping the weights. The undo is
exact: we log what the spiked gradient wrote into each moment beyond what the clean gradient would have written,
and subtract the part that has not yet decayed. Comparing the four arms (none, undo-m, undo-v, undo-m+v) splits the
lasting damage into the spike step's direct effect, the m channel, the v channel and their interaction.

**Contributions.**
1. **An instrument.** A bitwise-deterministic counterfactual fork harness for optimizer state, with a
   data-aligned clean twin and a determinism gate checked through spike windows, in-process and across processes,
   on NVIDIA and AMD MI300X hardware. A placebo floor of one-ulp perturbations measures the chaotic spread that any
   effect must exceed.
2. **A decomposition.** A causal, time-resolved split of loss-spike damage into direct, m-echo and v-stall parts,
   with an exact interaction term, tested against predictions fixed in a tagged preregistration before the runs.
3. **A repair family scored against that decomposition.** A reversible moment log (RML) that removes a spike's
   surviving contribution from Adam's moments after the fact, and a selective operator that applies resets,
   reference restores, band clamps or undos only on localized coordinates, all compared with clipping, skipping,
   resetting and SPAM-style baselines on the same spikes.

Main finding: [one sentence, filled from prereg-v3: either "[X]% of lasting damage is written after the spike step"
or the null "the damage is written at the spike step, and retroactive repair has a window of [Y] steps"].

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
art for the selectivity premise of our repair. All of these act at or before the spike step; we measure what such
rules leave behind.

**Adam's moments as carriers of history.** Patitucci and Mokhtari {cite:patitucci2026mvngrad} derive the response of
m and v to a single gradient spike. Biswas et al. {cite:biswas2026protected} show in a toy setting that the second
moment protects recent training and that clearing excess v on the affected rows acts like a full reset. Xu et al.
{cite:xu2026stored} and Guo et al. {cite:guo2026delayed} transplant or delay optimizer state and find effects that
the weights alone do not explain; "Newer Is Not Always Better" {cite:anon2026newer} studies the joint role of m and
v histories up to 7B. Ibrahim et al. {cite:ibrahim2024continual} report that inherited moments decay quickly after a
dataset switch, which is the null our decomposition must beat. Liu and Li {cite:liu2026finitehorizon} use paired
forks to study how minibatch perturbations propagate through AdamW in output time; we measure when lasting damage is
*written*, in mediator time, with exact undo instead of linearization.

**Counterfactual replay.** Pythia {cite:biderman2023pythia} resumes from released checkpoints and optimizer states on
the same data with an intervention, the precedent for a data-aligned clean twin. Deterministic training stacks
{cite:aithal2026megatrondet} make bitwise replay possible. Our contribution is not determinism; it is the use of
bitwise forks to edit stored moments on real and injected spikes and read the effect causally.

*Every component above has precedent; what we claim is the study and its finding (PLAN_V8 §5).*

## 3 Method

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
still diverge. We therefore run K placebo forks, each with a one-ulp perturbation, and report every effect in units
of this chaos floor σ_chaos.

### 3.3 Reversible moment log (RML)
During the window, a hook records for each parameter what the spiked gradient g_s wrote into each moment beyond the
clean gradient g\*_s:

  δm_s = g_s − g\*_s,  δv_s = g_s² − g\*_s².

For data spikes, g\*_s is the clean batch of the same data slot at the same weights, computed inside the hook
without touching model or optimizer state. At the top of a step t1 ≥ s1, the undo subtracts the part still alive:

  m ← m − Σ_s (1−β1) β1^(t1−1−s) δm_s,  v ← max(0, v − Σ_s (1−β2) β2^(t1−1−s) δv_s).

Weights and the step counter are left alone. The result is exactly the moments Adam would hold had it seen g\*
instead of g during the window, given the gradients actually seen afterwards. Undoing at lag τ = t1 − s1 keeps the
damage the memory wrote within τ steps and removes the rest.

### 3.4 Decomposition
With Y(arm) the end-of-run damage of each undo arm at τ = 0,

  D = Y(undo-m+v),  E_m = Y(undo-v) − Y(undo-m+v),  E_v = Y(undo-m) − Y(undo-m+v),
  I = Y(none) − Y(undo-v) − Y(undo-m) + Y(undo-m+v),

so Y(none) = D + E_m + E_v + I exactly. D is the direct effect of the spike step's own update; E_m and E_v are the
damage carried by each memory channel; I is their interaction. The protection share π = −I/E_m measures how much of
the m-echo's damage the inflated v cancels. Sweeping τ gives the cumulative damage written by the memory as a
function of lag.

### 3.5 Localization and selective repair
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

## 4 Experimental setup

**Model and data.** A nanoGPT model with 3 layers, 6 heads, embedding width 192 and context 256 (about 11M
parameters, most in the GPT-2 vocabulary embedding, tied with the output layer), trained on TinyStories at a pinned
dataset revision, about 100M tokens. The last 0.5% of tokens is held out for evaluation and never trained on.

**Optimization.** AdamW, learning rate 3×10⁻⁴ (constant), β = (0.9, 0.95), ε = 10⁻⁸, weight decay 0.1, global
gradient clipping at 1.0, batch 64, 2,000 optimizer steps.

**Spikes.** The main spike source is `corrupt_batch`: the batch at the injection step is replaced by corrupted
tokens for one step. At dose c = 1 the arm is that real spike; at c ∈ {10, 30} the spike's gradient G is planted with its direction fixed and its amplitude scaled by c. Spikes are injected at steps 1,000 and 1,800.
Planted v inflations with exact ground truth are used to check the localizer.

**Arms.** At each dose, none / undo-m / undo-v / undo-m+v at τ = 0 and a global cooldown arm. A remedy battery at
c = 1 compares RML at lag 3 with skipping the spike batch (plus a tighter clip), skipping the optimizer step (oracle-
and detector-timed), a one-time reset of m and v, a one-time reset of v alone, SPAM and its two halves (clip only,
reset only), ZClip, AdaGC and rollback. Baseline settings are reported as run.

**β regime.** β2 ∈ {0.95, 0.99, 0.999} at β1 = 0.9, and β1 ∈ {0.8, 0.95} at β2 = 0.95, on seeds 1–3, each read
one v-memory (1/(1−β2) steps) after the spike.

**Statistics.** The confirmatory runs use seeds 1–7; seed 0, used during development, is excluded from every test.
Each hypothesis has a direction and threshold fixed in the tagged preregistration (`prereg-v3`) before the runs.
Per-seed statistics are tested with a one-sided exact sign-flip test at α = 0.025 (with seven seeds the smallest
attainable p is 1/128). Hypotheses are tested in a fixed order within two families, stopping at the first failure.
K = 8 placebo forks per injection step and seed give the chaos floor.

**Hardware and determinism.** All runs are on one AMD MI300X with deterministic kernels; the bitwise gate is
re-checked on every changed training loop before its runs count. The total compute budget is 20 GPU-hours.

---

### Open items for the authors
- Fill the main-finding sentence and the abstract after scoring; keep the null version alongside until then.
- Check that every `{cite:key}` resolves in `references.bib`; `aithal2026megatrondet` and the two anonymous
  OpenReview submissions need their final venue or arXiv entries before camera-ready.
- §3.5 describes code that is CPU-tested but has not run on a GPU; drop or move it to the appendix if the localizer
  does not run before the deadline.
- The setup's arm list must be checked against what actually ran (prereg-v3 deviations go in the results note).
