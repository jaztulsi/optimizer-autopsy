# Research cycle 2: planned spikes

Research agent, 2026-12-18. Brief: `cycle_2_brief.md`, steps 1 to 3 plus a plan. Nothing was run; one old result was re-read.
Exploratory: nothing here changes prereg-v3 or approves code or GPU time.

## For Jasraj
**Worth a small side test: yes. Worth building the paper around: not yet.**
Spiking on purpose to train better has been done. The part I did not find is spiking, then removing only the damage to
Adam's memory, and checking that against fair controls.
We already have one real example: in our own 27 October run, the learning rate was raised 10 times for one step. Fifty
steps later the model was **0.017 better** than the normal run. By step 2000 the gain was gone (0.0008 worse).

| Steps after the start (step 160) | 50 | 150 | 500 | 1,840 (end) |
|---|---|---|---|---|
| Loss with the planned spike minus normal (below 0 is better) | −0.0168 | −0.0061 | −0.0030 | +0.0008 |

Why this proves little: one seed, one moment, very early training, where simply taking a bigger step may help. Training
loss did jump (4.60 against 4.47), so it was a small spike. Source: `results/mi300x_2026-10-27/t1_pilot/lr_bump/`.

For comparison, the other disturbances in the same October run (bad batches and planted gradients) moved the loss by
−0.000 to +0.005 at 50 steps, so the −0.017 stands out there. By 500 steps they scatter from −0.008 to +0.006, so the later
gains (−0.003) are inside that noise.

## Has it been done?
| Work | What it did | What it leaves open |
|---|---|---|
| Catapults in SGD, [2306.04815](https://arxiv.org/abs/2306.04815) | Triggers spikes by raising the learning rate; reports better test performance | SGD and GD, no optimizer memory |
| Primacy bias, [2205.07802](https://arxiv.org/abs/2205.07802) | Periodically resets parts of an RL agent and its optimizer statistics; reports optimizer-only reset does almost nothing | Random reset, not a spike; RL |
| Resetting the optimizer in deep RL, [2306.17833](https://arxiv.org/abs/2306.17833) | Resetting Adam's moments when the target changes helps | No spike |
| SPAM, [2501.06842](https://arxiv.org/abs/2501.06842) | Resets Adam's memory on a schedule | Planned resets, not planned spikes |
| Warm restarts, [1608.03983](https://arxiv.org/abs/1608.03983); snapshot ensembles, [1704.00109](https://arxiv.org/abs/1704.00109) | Scheduled learning-rate jumps; save and combine the models between them | No memory repair |
| Slingshot, [2206.04817](https://arxiv.org/abs/2206.04817), [2605.06152](https://arxiv.org/abs/2605.06152) | Spike cycles under adaptive optimizers, tied to grokking; one account blames low precision | Observed, not planned |
| Plasticity injection, [2305.15555](https://arxiv.org/abs/2305.15555); active forgetting, [2307.01163](https://arxiv.org/abs/2307.01163) | Deliberate disruption restores ability to learn new data | Not a spike |

"Keep the kick, undo the optimizer state" was **not found in this search**.

## Candidates (43). K = kept for the top 10, x = rejected with reason
**Kick:** 1 K clean kick (LR spike, then repair m and v) · 2 K kick on one layer only · 3 x plain LR spike schedule (published) ·
4 x cyclical LR (published) · 5 x SAM-style ascent step (large literature) · 6 x gradient noise every step (published,
not a spike) · 7 x kick along the top curvature direction (needs the localizer on GPU; later).
**Reset and plasticity:** 8 x shrink-and-perturb (published) · 9 x reset dormant units (published) · 10 x reset m on a
schedule (SPAM) · 11 K kick aimed at v-frozen coordinates · 12 K kick, then score on new data · 13 x embedding reset
(published).
**Placement:** 14 K kick right after a data shift · 15 x put rare data after a spike (backwards: inflated v weakens it) ·
16 x replay the spike batch (used in production) · 17 x kick on rare-token rows (hard to score on the proxy) ·
18 K choose the moment by a measured sharpness signal (timing).
**State writing:** 19 K raise v on purpose to protect chosen rows · 20 x lower v on stale coordinates (close to Wortsman's
spike trigger) · 21 x write m as a steering direction (no clear test) · 22 K per-layer v scaling as a learning-rate
control, against plain per-layer LR.
**Vaccination:** 23 K small early kicks, then a large one: is damage smaller? · 24 x repeated corrupted batches as
vaccine (same test, more confounds).
**Probe:** 25 K spike map: a tiny known kick at many moments; does the response size predict where real spikes hurt? ·
26 x probe per layer every step (too costly).
**Other fields:** 27 x annealing temperature (= LR schedule) · 28 x stochastic resonance (no testable prediction here) ·
29 x controlled burn (same as 23) · 30 x chaos engineering (same as 25) · 31 x dither against rounding (low-precision only) ·
32 K evolution: fork several kicks, keep the best (our forks make it exact) · 33 K average the kicked forks · 34 x
learned controller that chooses spikes (too big) · 35 x sleep-like replay after a kick (no clear test) · 36 x
population-based training of spike settings (published method, costly) · 37 x immune memory of spike signatures (that is
detection, not use) · 38 x lottery-ticket pruning after a kick (different paper).
**Methodology:** 39 K norm-matched random perturbation control · 40 K shuffled-order ruler beside every gain ·
41 K same total learning rate control · 42 x more placebos (already in v2) · 43 K report gain as a curve over time,
not one end value.

## Best 3 and a backup
Scores are judgment calls, 1 to 5.

### A. Clean kick (novelty 3, feasibility 4)
Raise the learning rate briefly, then restore v to its pre-kick value and shrink m with it.
- **Why it might work [speculative]:** the kick moves the weights; the raised v then slows learning. Removing that keeps the move.
- **Can fail:** repaired kick ends no lower than the unrepaired kick, or no lower than equal-size random noise.
- **Closest:** 2306.04815 (no memory), 2205.07802 (random resets). **Strongest objection:** the early gain is just extra learning rate.
- **Test:** fork at steps 160 and 1000; k = 10, width 1 and 20. Arms: normal; kick; kick + repair; same total LR spread
  smoothly; random weight noise of equal size; four shuffled orders. Read at +50, +150, +500, end. 3 seeds.
  **Stop** if kick + repair is within 0.0047 of the smooth-LR arm at +500. About 0.3 to 0.5 GPU-h.

### B. Spike map (novelty 4, feasibility 3)
Apply a tiny known kick at many points and record how large and long the loss response is. Use it as a health reading.
- **Prediction:** response size at step t ranks how much a planted spike at t hurts (rank correlation above 0.6, 8 points).
- **Closest:** Bai, [2506.04805](https://arxiv.org/abs/2506.04805), predicts spikes from curvature along the gradient; a
  search for a kick-response predictor returned nothing (one query, so weak).
  **Objection:** curvature measures it more cheaply.
- **Test:** 8 fork points × (normal, tiny kick, planted spike), 200 steps each, 3 seeds. About 0.2 GPU-h.

### C. Kick for new data (novelty 3, feasibility 3)
Kick, repair, then train on a different kind of text and score how fast it is learned.
- **Prediction:** repaired kick reaches the normal run's new-data loss in at least 10% fewer steps.
- **Closest:** active forgetting and plasticity injection (deliberate disruption, no spike). **Objection:** a 3-layer model
  may show no plasticity loss at all. **Test:** A's arms plus a second dataset; needs a new data shard. About 0.4 GPU-h.

### Backup. Average the kicked forks (novelty 2, feasibility 4)
Fork several kicks from one state, train briefly, average the weights. Close to model soups
([2203.05482](https://arxiv.org/abs/2203.05482)), SWA ([1803.05407](https://arxiv.org/abs/1803.05407)) and WASH
([2405.17517](https://arxiv.org/abs/2405.17517)). Compare at equal total compute: N forks cost N times as much.

## Plan
1. **Now, free (done):** re-read the October learning-rate run.
2. **Jasraj decides:** code for test A, and up to 0.5 GPU-h after prereg-v3 and the RML block.
3. **Coding:** save v at the fork; the repair step (Spec 1's paired move); smooth-LR and matched-noise arms. CPU tests in CI.
4. **Reviewer and Tester:** check the code and pass rules before any run. Write the stop rule down first.
5. **GPU, one seed (about 0.15 GPU-h).** Go on to 3 seeds only if repair beats the smooth-LR arm.
6. **If it passes:** run B on the same session; consider C. **If it fails:** report it as one limitation line and stop.

**For the 22 January paper (cheap, useful either way):** controls 39, 40, 41 and 43. **Later work:** B, C and the backup.

## What this search covered
4,104 records from 22 OpenAlex queries (3,959 unique titles) and 97 from 9 arXiv queries; 540 passed a title filter;
about 120 titles and 45 abstracts read; full text searched for keywords in 2 papers; none read end to end. Two web
searches and 4 kill queries. Raw results are in the session scratchpad. The wording "not found" is deliberate.
**Not done:** close reading of 10 to 15 papers, and separate kill searches for all ten kept candidates.
