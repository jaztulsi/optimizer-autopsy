# Build spec: clean-kick test, one seed

Research agent, 2026-12-18. **Jasraj approved on 18 Dec:** code this and run it on one seed ("Yes, set it up", answering
"Do you want the planned-spike test coded and run on one seed?"). The three-seed run is **not** approved. Exploratory,
outside prereg-v3. Where this differs from `cycle_2_planned_spikes.md`, this file wins.

**Question:** does a learning-rate kick followed by a memory repair beat spending the same extra learning rate smoothly?

## Setup
Proxy, v2's data and config, seed 1, betas (0.9, 0.95), constant LR 3e-4. Fork points s = 160 and 1000. Each fork runs
500 steps (`max_steps` = s + 500). Kick: `lr_bump`, factor k = 10, width 1.

## Arms (per fork point)
1. **clean.**
2. **kick.**
3. **kick + repair.** Save v at the top of step s. At the top of step s + 1 + 10 (ten steps after the kick), per coordinate:
   v_new = min(v_now, v_saved); r = sqrt(v_new / v_now), r = 0 where v_new = 0 (this covers 0/0); m ← r·m; v ← v_new.
   Weights and Adam's step counter are untouched.
4. **smooth LR.** No kick; every step from s uses LR × (1 + (k − 1)/500), the same total extra learning rate.
5. **noise.** No kick; at the top of step s + 1 add seeded Gaussian noise to w, per tensor with the same norm as
   w(kick) − w(clean) at that point.
6. to 9. **four shuffled data orders** (`probes.data_order`), no kick.

**Why the repair waits:** at step s the kick changes only the size of the weight update. m and v are the same as in the
clean run until gradients are taken at the kicked weights, so a repair at s + 1 would do nothing.

## Measure
Held-out loss minus clean at +1, +11, +50, +150 and +500; the step losses; the fraction of coordinates where v fell in
the repair.

## Rule for this one seed (go or no-go, not a claim)
- **Go to a three-seed request:** at +500, kick + repair is lower than smooth LR by more than 0.0047 nats, and lower than
  kick alone, at one or both fork points.
- **Stop:** otherwise. Report it either way.
- An arm with a nonfinite loss counts as failed. If clean diverges, the fork point is excluded.

## Cost
9 forks × 500 steps × 2 fork points = 9,000, plus about 1,160 priming: about 10,200 steps, **0.11 GPU-h** (estimate).

## To build
Save v at the fork; the repair `pre_step`; the smooth-LR and noise arms; a horizon limit per fork point. CPU tests in CI:
the repair never raises v or |m|, does nothing when v_saved ≥ v_now, gives no NaN at 0/0; smooth LR's extra total equals
the kick's; noise norms match.

## Order
Coding writes it → Reviewer and Tester check → Jasraj approves any commit or push → Tester runs it in a booked GPU
session, after prereg-v3 and the RML block.

## Revision 2: how to give it a real chance (18 Dec, after reading further). Overrides the text above where they differ.

**Why the October gain probably faded [inference].** Adam training tends to settle where preconditioned sharpness is about
38/η (Cohen et al., [2207.14484](https://arxiv.org/abs/2207.14484), mainly large or full batch). A catapult moves to a
flatter place, then sharpness can climb back while η is unchanged. Warmup studies find the lasting value of flattening is
that a **larger learning rate becomes usable** ([2406.09405](https://arxiv.org/abs/2406.09405),
[2110.04369](https://arxiv.org/abs/2110.04369)). So a kick at unchanged η may gain little for long.

| Lever | Choice |
|---|---|
| Size | Must cross the instability threshold, which depends on the current state. Find it; do not fix k = 10 |
| Repair time | After the loss is back to its pre-kick level. Removing high v during the blow-up removes the brake |
| Afterwards | Spend the flatness: continue at a higher η |
| Repeat | Only if one kick's gain fades but is real |
| Moment | Early (like warmup) against late (sharpness already at its plateau) |

**Stage 0, find the threshold (about 0.03 GPU-h).** At s = 160 and 1000, k ∈ {3, 10, 30}, width 1, 200 steps, seed 1. A
k counts if step loss rises at least 0.05 above clean and returns. Record the steps to return, T. Use the smallest such k
and repair delay max(10, T) in stage 1. If no k counts, stop. (Curvature from `localizer/curvature.py` may be logged; it
has not run on a GPU.)
**Stage 1, the test above** (about 0.11 GPU-h), with that k and delay.
**Stage 2, only if stage 1 passes (about 0.2 GPU-h, separate approval).** After repair, raise η to 1.5 × and 2 × and keep
it. Baseline: the same η reached by a smooth ramp over the same steps (warmup), which is the strong rival. Pass: the
kicked run stays finite and ends lower than the ramp by more than 0.0047 nats.
**Stage 3:** three seeds.

## Revision 3: two added checks (18 Dec). Overrides the text above where they differ.
**Approved by Jasraj on 18 Dec** ("Add both"): the beta1 dip and the beta2 = 0.999 run, one seed. Stage 2, three seeds,
commits and the GPU session still need their own yes. Reasons and math: `planned_spikes_methods_v2.md`.

**A. beta1 dip, in stage 0.** Two more arms per fork point: at the top of step s set every parameter group's beta1 to
b in {0.5, 0}; at the top of step s + 20 set it back to 0.9. LR, beta2, m, v and the step counter are untouched. 200 steps.
Judge it with stage 0's rule (step loss at least 0.05 above clean, then returns). Report all results beside the LR kicks.
- A response: ask Jasraj about a full dip test. Do not add the dip to stage 1 without that yes.
- No response at b = 0: drop the dip at this batch size.
- The dip also makes single steps noisier (up to 4.4x at b = 0), so a response alone does not prove the stability mechanism.
- If only the dip responds and no k does, stage 1 does not run.

**B. beta2 = 0.999, in stage 1.** Repeat the nine stage 1 arms at betas (0.9, 0.999), from that setting's own priming run
(never a beta2 = 0.95 snapshot). Use the same k and repair delay as at 0.95, so only beta2 changes. If the kicked run has not
returned to clean by the repair, report that and do not retune.
- **Prediction, fixed now:** the repair's gain at +500, loss(kick) - loss(kick + repair), is larger at 0.999 than at 0.95.
- Apply the go rule to each beta2 separately. The margin is the larger of 0.0047 and the SD of that setting's own four
  shuffled runs. Two settings and two fork points give four chances to pass, so report all four; a pass is only a reason to
  ask for three seeds.

**Added cost (estimate):** A 800 steps, about 0.01 GPU-h; B about 10,200 steps, about 0.11 GPU-h. Stages 0 and 1 together:
about 0.26 GPU-h.
**Added CPU tests:** beta1 is back to 0.9 in every group after the dip, also when a fork ends inside it; a dip with b = 0.9
is bitwise equal to clean; the 0.999 arms refuse a snapshot primed at another beta2.

## Revision 4: three added ideas (19 Dec). Overrides the text above where they differ.
**Approved by Jasraj** ("Add all three"): the two-knob test, the ringdown meter and the plus/minus twins, one seed. Still needing
their own yes: the shaped pulse, stage 2, three seeds, commits and the GPU session. Background: `planned_spikes_research_plan.md`.
All three use betas (0.9, 0.95) priming. **The Reviewer checks the math in D and E before they are coded.**

**Two corrections to the plan, made before any run:**
- `k* = 38/(eta h)` is the threshold for an LR raise that *lasts*. Stage 0's kick lasts one step, so it cannot be compared
  with k*. D now predicts the one-step loss rise for the kicks, and uses the frequency only for the 20-step dips.
- An AdamW weight step is linear in the LR. Averaging the twins right after the kick therefore gives back the clean run.
  E now averages after both twins have trained on.

**C. Two-knob test (step 0b, with stage 0).** s = 1000 only. Two arms: beta2 = 0.99 and 0.995, beta1 = 0.9, from the top of step s
to the top of s + 20, then back to 0.95. LR, beta1, m, v and the step counter are untouched. 200 steps. Same response rule as stage 0.
- Compare 0.99 with the b = 0.5 dip (ratio 0.10), and 0.995 with the b = 0 dip (ratio 0.05), at s = 1000.
- Only beta1 responds: fits the stability threshold, **but also plain step noise**, which a dip raises and a beta2 switch
  does not. Report whether the loss gap grows over several steps (instability) or jumps at once (noise). This is a hint, not proof.
- Both respond alike: fits the ratio boundary. Only beta2 responds: fits neither. Report it.
- Neither responds: repeat all four arms once with a 100-step switch. Still nothing: inconclusive, stop.

**D. Ringdown meter (step 0c, with stage 0).** s = 160, 400, 700 and 1000, snapshots from the one priming run. Taps: `lr_bump`
width 1, factors 1.10 and 1.05, plus clean; 60 steps. Let x(t) be tapped minus clean weights, with t = 0 at the top of step
s + 1; g the clean gradient at step s + 1; u the tapped minus clean gradient at that step (about H x(0)).
1. **Halving check:** norm(x_1.10(t) - 2 x_1.05(t)) / norm(x_1.10(t)) at most 0.2 for t = 0 to 20. If it fails, stop D at that point.
2. **Kick size.** With e = 0.10, the predicted rise in step loss at s + 1 for a kick k is
   ((k - 1)/e) g·x(0) + 0.5 ((k - 1)/e)^2 u·x(0). Write the predictions for k = 3, 10, 30 to disk before reading stage 0's results.
3. **Frequency.** y(t) = u·x(t), times 0.9^(-t/2) to undo the fading, then a Hann-windowed spectrum. Take the highest-frequency
   peak at least 10x the median power; both taps must agree within one bin (2 pi/60). Then
   eta h = (1.9 - 2 sqrt(0.9) cos(theta))/0.1. Predict that the b = 0.5 dip responds if eta h > 6, and the b = 0 dip if eta h > 2.
- **Pass, size:** at both stage 0 fork points, the predicted rise at the smallest k that counts is within a factor of 2 of the
  measured one. If no k counts, use k = 30.
- **Pass, frequency:** a clear peak, and all four dip predictions (two dips, two fork points) right. Four yes/no calls can come right by luck, so this is weak evidence.
- **Kill:** that half fails its pass rule. The two halves are judged separately. s = 400 and 700 only show how the reading drifts.

**E. Plus/minus twins (step 1b, with stage 1).** s = 160 and 1000, beta2 = 0.95, stage 1's k. The plus twin **is** stage 1's kick arm.
One new arm: the minus twin, `lr_bump` with factor 2 - k (negative for k > 2, so this one step goes backward), 500 steps.
- At +50, +150 and +500 average the twins' weights and evaluate held-out loss; no optimizer step is taken on the average.
- Control: the same for all six pairs of the four shuffled clean runs; use their mean.
- **Pass:** at +500 the twin average beats clean **and** the control mean, each by more than 0.0047 nats, at one or both fork points.
  **Otherwise** killed as a method, still reported as a control. A nonfinite twin counts as failed.
- Also report (loss(plus) + loss(minus))/2 - loss(clean), which needs no averaging.
- If only the plus twin beats clean, the gain was a bigger step, not the spike.

**Added cost (estimate, 95,000 steps per GPU-hour):** C 400 steps; D 720; E 1,000; C's one repeat 800. At most 2,920 steps,
**0.031 GPU-h**. Stages 0 and 1 together: about 0.29 GPU-h.
**Added CPU tests:** beta2 is back to 0.95 in every group after the switch, also when a fork ends inside it; a switch to 0.95 is
bitwise equal to clean; a tap of factor 1 is bitwise equal to clean; on a small quadratic with fixed v, D recovers a known eta h;
a negative LR factor is accepted and the mean of the twins' weights at the top of s + 1 equals clean to rounding; averaging leaves both source runs unchanged.

## Revision 5: swap ceiling and old-memory arms (19 Dec). Overrides the text above where they differ.
**Approved by Jasraj** ("Add the swap ceiling and old-memory arms too"), one seed. The tap early-warning test (plan idea 7), the shaped
pulse, stage 2, three seeds, commits and the GPU session still need their own yes.

**F. Three arms in stage 1.** s = 160 and 1000, beta2 = 0.95 only, stage 1's k. All act once, at the same step as the paired repair:
the top of step r = s + 1 + delay. 500 steps from s, same held-out evaluations as stage 1. Adam's step counter is untouched.

| Arm | Weights at r | m and v at r |
|---|---|---|
| F1 swap ceiling | kicked run | clean twin at r |
| F2 reverse swap | clean twin at r | kicked run |
| F3 old memory | kicked run | saved at the top of step s, before the kick |

F1 uses the clean twin, so it is an oracle reference, not a method. F3 uses only what the run itself had.

**Reading at +500, margin 0.0047 nats, each fork point reported separately:**
- **F1 does not beat smooth LR at either fork point:** stop memory repair for planned spikes at this setting. Strong evidence, not a strict bound,
  since another repair could by chance do better than clean memory. If the paired repair passes the go rule while F1 fails, treat
  that pass as suspect and do not ask for three seeds on it.
- **F1 beats smooth LR, the paired repair does not:** there is room for a better repair.
- **Paired repair does not beat F3 by the margin:** the simple version is the method; ours adds nothing here.
- **F2 minus clean:** the cost of the memory damage alone. Below the margin: there was little for any repair to fix.

**Added cost (estimate):** 3 arms x 500 steps x 2 fork points = 3,000 steps, about 0.032 GPU-h. Stages 0 and 1 together: about 0.32 GPU-h.
**Added CPU tests:** with k = 1, F1 and F2 are bitwise equal to clean; F1 and F3 leave the weights bitwise unchanged at r, and F2
leaves m and v unchanged; the clean state is taken at r, not at s; F3 restores the m and v saved at s exactly; swapped tensors are copies, so no run edits another.
