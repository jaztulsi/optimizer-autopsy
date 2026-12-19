# Spikes on demand: can a deliberate spike help training?

Research agent, 2026-12-18. Idea from Jasraj: cause spikes on purpose and use them instead of only fighting them.
**Proposal only.** Nothing run. Labels: [known], [derived], [speculative].

## Verdict
The plain form ("spike on purpose to train better") is already published. One sharper question looks open:
**is a spike's benefit carried by the weights and its cost by Adam's memory, so that we can keep one and remove the other?**

## Prior work
| Work | What it shows | Effect on the idea |
|---|---|---|
| Zhu et al., [2306.04815](https://arxiv.org/abs/2306.04815) | Spikes in SGD are "catapults". Raising the learning rate (also cyclically) triggers them on purpose; more of them gave better test performance | Spikes on demand is **taken** for GD/SGD |
| Lewkowycz et al., [2003.02218](https://arxiv.org/abs/2003.02218) | Large learning rates throw the model into a flatter region | Mechanism, taken |
| Loshchilov and Hutter, [1608.03983](https://arxiv.org/abs/1608.03983) | Warm restarts: periodic learning-rate jumps | Scheduled jumps, taken |
| Thilak et al., [2206.04817](https://arxiv.org/abs/2206.04817) | With adaptive optimizers, grokking came at the onset of spike cycles ("slingshot") | Useful spikes under Adam-type optimizers, partly taken |

Not found: a test, on language-model pretraining with Adam, that separates what an induced spike does to the weights from
what it leaves in m and v. Search was small (two web searches, six arXiv queries, abstracts and one full-text grep), so
"not found" is not "new".

## Math
1. **Right after a spike Adam learns less [derived].** A spike of z times the normal gradient size scales later steps on
   that coordinate by 1/√(1+ε2 z² β2^t). So placing important data just after a spike is backwards: it is written more weakly.
2. **Adam catapults limit themselves [known mechanism, derived use].** A learning rate raised k times lowers the stability
   limit to about 38/(kη) on preconditioned sharpness (Cohen et al., β1 = 0.9). The blow-up grows v, which shrinks the
   step again. After the rate returns, v stays high for about 1/(1−β2) steps. This hangover may eat the SGD benefit
   [speculative].
3. **So split it [speculative].** Keep the weights the spike reached, and repair m and v (restore v to its pre-spike
   level and shrink m with it, Spec 1's paired move).

## Holes
- v2 found ten data-order forks all ended 0.026 to 0.040 nats **below** the clean run. Any perturbation can look
  "beneficial" against that one run. Shuffled-order forks and random weight noise are required controls.
- The proxy is tiny, runs a constant learning rate, and may not be at the stability edge. A null there is weak evidence.
- `undo.py` cannot undo a learning-rate spike (its dm and dv are zero). Repair needs a saved pre-spike v.
- Repair removes the thing that stops an echo; unpaired v repair was the worst arm in v2.
- Extra learning rate is not free: compare with a plain schedule that spends the same total learning rate.

## Spec 4 (exploratory, after Specs 1 to 3)
- **Hypothesis:** an induced spike followed by paired m/v repair ends lower than the clean run, the unrepaired spike and
  equal-size random weight noise.
- **Setup:** proxy, betas (0.9, 0.95), fork at step 1000, learning rate times k ∈ {3, 10} for 20 steps, read at step 1999.
- **Arms:** clean; spike; spike + paired repair; random w noise matched to the spike's weight displacement; four
  shuffled-order forks.
- **Pass:** spike + repair is below every other arm by more than the shuffled-order SD (0.0047 nats) on 3 of 3 seeds.
- **Falsified:** it is not below the clean run, or random noise does as well. Then the spike direction is not special.
- **Cost:** about 11 forks × 1,000 + 1,000 priming = 12,000 steps, 0.13 GPU-h per seed, 0.4 for three. Estimate.
- **Code needed:** save v at the fork, the repair closure, the matched-noise arm.
- **Priority:** below Spec 1, which tests the repair move this needs.

## Planned spikes as an algorithm version ("Pulse and Repair") [speculative]
Every N steps: (1) save v; (2) raise the learning rate k times for a few steps; (3) restore v to the saved level and
shrink m with it (Spec 1's paired move); (4) continue. Spec 4 tests one cycle; N is only worth tuning if one cycle wins.
Planned *resets* of Adam's memory already exist (SPAM, every 500 steps). Planned spikes followed by repair: not found.

**Hand math test (frozen-gradient model, one coordinate, spike z times normal).** Effective steps lost if nothing is
repaired, using (2/a)·ln((1+√(1+X))/2) + (1−1/√(1+X))/2 with X = (1−β2) z² and a = −ln β2:

| β2 | z = 3 | z = 10 |
|---|---|---|
| 0.95 | about 3.9 | about 22 |
| 0.999 | about 4.5 | about 48 |

With repair the model loses none. So each planned spike costs this much unless repaired. The **benefit** cannot be shown
by this math or by a single-valley toy problem: it needs a real loss surface, so only a training run tests it.

## Corrupting on purpose: already partly tested by our own v2 run (seed 0) [known]
v2 corrupted one batch at steps 160, 1000 and 1800. Loss against the clean run at the end, in nats (above 0 is worse):

| Arm | dose 1 (the real corrupted batch) | dose 10 and 30 (amplified) |
|---|---|---|
| Left alone | −0.0001 to +0.0024 | +0.008 to +0.025 |
| Memory repaired (undo m and v), weights kept | +0.0020 to +0.0026 | −0.0006 to +0.0023 |

No arm here shows a useful gain: the best value is far inside the shuffled-order SD (0.0047, measured at step 1800). So one
corrupted batch plus repair did **not** help in this setup. Limits: one seed, one bad step, small model, and "undo" restores
clean-gradient memory, not the saved pre-spike v. A learning-rate spike moves the weights differently and is untested.

**How corruption could still help, from prior work [known]:**
- Small noise on every step acts as a regularizer (label noise, [2106.06530](https://arxiv.org/abs/2106.06530); gradient
  noise, [1511.06807](https://arxiv.org/abs/1511.06807)). That is steady mild noise, not a spike.
- Forget and relearn: wiping part of a model on purpose, then retraining ([2202.00155](https://arxiv.org/abs/2202.00155);
  embedding resets for language adaptability, [2307.01163](https://arxiv.org/abs/2307.01163)). The gain is adaptability,
  which a held-out loss on the same data would not show.
- So a version worth testing [speculative]: repeated mild corruption, or a spike aimed at chosen parameters, scored on
  **adapting to new data** as well as held-out loss.

## Other uses, not yet checked
- **Spike as a shield:** inflate v on chosen rows to protect what they learned. Close to Biswas 2026.
- **Re-serving the spike batch** after recovery is already used in production (LING report, per search summary).
