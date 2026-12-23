# Planned spikes: research plan

Research agent, 2026-12-18. One place for the whole line of work. Build details stay in `spec_clean_kick.md` (Revision 5).
**Approved by Jasraj:** coding, and one seed of stages 0 and 1 including the beta1 dip, beta2 = 0.999, and
ideas 1 to 3 (19 Dec, "Add all three"), 5 and 6 (19 Dec).
**Not approved:** ideas 4 and 7, stage 2, three seeds. Stages 0 and 1 and ideas 1 to 3, 5 and 6 ran on seed 1 on the MI300X in
the 19–20 Dec session (UTC) (`research/autopsy/clean_kick.py`); the verdict below is a stop.
Labels: [K] published, [M] derived here and not independently checked, [S] speculative.

## Verdict, seed 1: stop (checked 22 Dec 2026)
Run: MI300X, seed 1, the 19–20 Dec session (UTC); `results/mi300x_2026-12-19/extra/clean_kick/clean_kick.json` and `clean_kick.log`, made by
`research/autopsy/clean_kick.py`. Δ = 0 gate: 0.0. One seed is a go or no-go, never a claim.

**Stage 1 fails in all 4 cells.** Val loss at +500 minus the clean run, nats; a cell goes only if kick + repair beats
smooth LR by the margin (the shuffled-order SD of that cell, or 0.0047 where noted).

| Cell | kick | kick + repair | smooth LR | margin | go |
|---|---|---|---|---|---|
| β2 = 0.95, step 160 | +0.0138 | +0.0045 | −0.0111 | 0.0088 | no |
| β2 = 0.95, step 1000 | −0.0014 | −0.0012 | −0.0002 | 0.0047 | no |
| β2 = 0.999, step 160 | −0.0044 | +0.0000 | −0.0152 | 0.0086 | no |
| β2 = 0.999, step 1000 | −0.0003 | −0.0008 | −0.0004 | 0.0050 | no |

- **Idea 5's stop rule fires.** The swap ceiling (kicked weights, clean m and v) does not beat smooth LR by 0.0047 at
  +500 (β2 = 0.95, the only setting it ran at): +0.0023 against −0.0111 at step 160, and −0.0012 against −0.0002 (a gap of 0.0010) at step 1000. So no memory
  repair is likely to make a planned spike pay at this setting, and memory repair for planned spikes stops here.
- **Idea 6:** our paired repair beats "put the old memory back" by 0.0073 at step 160 (+0.0045 against +0.0118), but
  not at step 1000, where the old memory is better by 0.0016. The memory damage alone (reverse swap) is small: +0.0037
  and −0.0008.
- **Idea 3 (twins)** fails at every horizon (50, 150, 500) in both cells.
- **Idea 2 (ringdown)** passes its halving check at steps 160 and 400 and fails at 700 and 1000; its size and frequency
  rules both fail.
- **Stage 0** picked kicks of 10 at step 160 and 3 at step 1000.
- **Caveat:** every shuffled-order fork ended 0.027 to 0.087 nats below the clean run, so reading the text in order
  costs more than any arm here gains or loses.

Stages 2 and 3 do not run. Ideas 4 and 7 stay unapproved. The code and its CPU test are kept so the stop can be
reproduced.

## The question
Can we cause a small spike on purpose, clean up what it leaves in Adam's memory, and end up better than plain training
given the same compute? Strongest rival: raising the learning rate gradually (warmup).

## The method if every part works: measure, pulse, repair, verify
1. **Measure** how close training is to the point where it spikes (idea 2).
2. **Pulse** just past that point, with an LR kick or a momentum dip (idea 1).
3. **Repair** Adam's memory only when the steps it would win back are worth it. This uses the stall law already in
   `docs/novelty/method.md` section 2.3.
4. **Verify** against a twin that had no spike; keep the result or go back.
Each part has its own test, so a failure says which part failed.

## Novelty check of every idea
Boundary: cycle 2's searches, plus on 18 Dec 5 web searches, 18 arXiv abstract queries, and passages from the downloaded
papers. Many arXiv queries returned nothing, which is weak evidence. No paper was read end to end.
**"Not found" is not "new".**

| Idea | Nearest work | Verdict |
|---|---|---|
| LR kick to cause a spike | 2306.04815 | **Published** (SGD/GD) |
| Kick, then repair only Adam's memory | SPAM 2501.06842; 2205.07802 | Not found |
| Repair-value formula | our own method.md 2.3 | **Already ours**, not a new result |
| Momentum dip as a spike | 1cycle 1708.07120 lowers momentum as LR rises; 2609.18314 maps spikes over fixed (beta1, beta2) | Parts published; a timed dip to trigger a spike: not found |
| Dip, then climb | 1cycle; warmup 2406.09405 | Weak novelty; close to 1cycle |
| Keep or undo | population-based training 1711.09846 | **Known idea**; a tool, not a claim |
| Idea 1. Two-knob boundary test | 2609.18314 (fixed betas for a whole run) | Not found |
| Idea 2. Ringdown meter | Kim and Lee, ICML 2026 (curvature without Hessian products); 2605.23476 | Not found as a frequency reading from exact twins |
| Idea 3. Plus/minus twins | antithetic sampling (old, other uses) | Not found for spikes |
| Idea 4. Shaped pulse | input shaping in control; Chebyshev step schedules 2103.01338 | Not found; most speculative |

## New ideas, best first

### 1. Two-knob boundary test: what actually makes Adam spike?
2609.18314 reports that spikes appear when (1 - beta2)/(1 - beta1) is small, with a roughly linear boundary [K]. Our
setting is at 0.5. Two theories then disagree:
- **Stability threshold** (2207.14484): only beta1 sets it, so raising beta2 should not trigger a spike.
- **Ratio boundary** (2609.18314): only the ratio matters, so lowering beta1 and raising beta2 should act alike.

| Ratio | By beta1 | By beta2 |
|---|---|---|
| 0.10 | beta1 = 0.5, beta2 = 0.95 (approved) | beta1 = 0.9, beta2 = 0.99 (approved) |
| 0.05 | beta1 = 0, beta2 = 0.95 (approved) | beta1 = 0.9, beta2 = 0.995 (approved) |

Switch for 20 steps, then switch back, against an exact twin. **Both outcomes teach something.** Only beta1 responds:
threshold, or just the extra step noise a dip brings. Both respond alike: ratio. Neither: the batch is too small or 20 steps is too short; inconclusive.
**Confound:** Adam's bias correction depends on beta2 (1 - 0.995^160 is only 0.55), so a switch at step 160 also shrinks
steps. Run the beta2 arms at s = 1000 only. Added cost: 400 steps, about 0.005 GPU-h.
**Objection:** their boundary comes from whole runs, and 20 steps may not show it. If neither responds, try W = 100 once.

### 2. Ringdown meter: size the spike instead of guessing
Tap the model with a tiny kick and watch how the gap to its exact twin rings. For a steep direction with curvature h
(after Adam's scaling), the gap follows x(t+1) = (1 + b - (1 - b) eta h) x(t) - b x(t-1), with b = beta1. While it rings [M]:
- it fades by sqrt(b) per step whatever the curvature (0.949 at b = 0.9);
- the curvature sits in the frequency: eta h = (1 + b - 2 sqrt(b) cos(theta)) / (1 - b).
So the smallest *lasting* LR raise that should spike is k* = 38 / (eta h) at b = 0.9. **Corrected 19 Dec:** stage 0's kick lasts one
step, so k* does not size it. The tap's first-step gradient change predicts that kick's loss rise instead (spec revision 4, D).
- **Test:** tiny kick at four points, 60 steps, two tap sizes plus clean. Check that halving the tap halves the response.
  Then compare the predicted loss rise with stage 0's kicks, and the frequency with the beta1 dips.
- **Pass and kill rules:** spec revision 4, D. Size and frequency are judged separately.
- **Why we can do it:** bitwise replay makes the twin gap almost noise-free.
- **Objections:** many directions ring at once; batches and v change during the reading; one Hessian product may be cheaper.
  Compare with `localizer/curvature.py` once it has run on a GPU. Cost about 0.01 GPU-h plus priming.

### 3. Plus/minus twins: is it the spike or just the extra step?
Run one twin with LR factor 1 + (k - 1) and one with 1 - (k - 1) for one step, train both on, then average
their weights (averaging straight after the kick only gives back the clean run; corrected 19 Dec). The straight
part of the kick cancels; what remains is the second-order part, which includes any flattening [M].
- **Reading:** the average beats clean: the spike itself helps. Only the plus twin beats clean: it was just a bigger step.
- **Kill as a method:** at +500 the average does not beat both clean and the control by more than 0.0047 nats.
- Averaging alone can lower loss, so add averages of pairs of shuffled clean runs (already in stage 1) as the control.
- Cost 1,000 steps, about 0.01 GPU-h (the plus twin is stage 1's kick arm). The minus twin takes a large backward step and may diverge at k = 30.

### 4. Shaped pulse: move without ringing [S]
Cranes avoid swinging a load by splitting a push in two, timed half a swing apart. Split the kick the same way: shares
1/(1 + K) and K/(1 + K), K = sqrt(b)^(pi/theta), with theta from idea 2. Prediction: smaller loss spike for the same total push.
Useful the other way round too: raising the LR without causing a spike. **Run only if idea 2 gives a clean frequency.**

### Considered and dropped
- **Vaccine** (raise v early so a later spike is capped): against a spike of size z it helps only if v is raised by about
  z^2 (1 - beta2)/beta2 [M], and slows learning meanwhile. Clipping is simpler.
- **A second AI model that designs spikes:** idea 2 may give the size directly; nothing to learn from until a spike works.
- **More training on spiked data:** v2 showed no useful gain at seed 0.

## Order, gates and cost
| Step | What | Runs if | GPU-h (estimate) | Status |
|---|---|---|---|---|
| 0a | LR kicks of 3, 10, 30; beta1 dips 0.5, 0 | main experiments are done | 0.04 | approved, one seed |
| 0b | Idea 1's beta2 arms | with 0a | 0.004 (0.013 with its one repeat) | approved, one seed |
| 0c | Idea 2's taps | with 0a | 0.008 | approved, one seed |
| 1a | Kick + repair at beta2 0.95 and 0.999 | an LR kick works in 0a | 0.22 | approved, one seed |
| 1b | Idea 3's twins | with 1a | 0.011 | approved, one seed |
| 1c | Ideas 5 and 6 (swap ceiling, old memory) | with 1a | 0.032 | approved, one seed |
| 2 | Higher LR after repair, against warmup | 1a passes | 0.2 | not approved |
| 3 | Three seeds, own tagged preregistration | 2 passes | to be priced | not approved |
Ideas 1 to 3 add at most 0.031 GPU-h (Jasraj approved about 0.035). Ideas 5 and 6 add 0.032. Ideas 4 and 7 are not approved.

**Also free, before any GPU time:** multiply the stall law's lost steps by the logged loss slope. If that is below 0.0047
nats at beta2 = 0.95, stage 1 cannot see the repair there; say so in advance.

## Rules that keep it honest
- Predictions and kill rules above are fixed before the run; later changes get a date and a reason.
- Every gain is shown beside the shuffled-order spread for its own setting. Report every arm, including failures.
- Compare at equal compute. One seed is a go or no-go, never a claim.
- At beta2 = 0.999 the clean run may spike by itself (ratio 0.01). If it does, say so and treat that fork as inconclusive.

## What it can give the paper
- **If 0 and 1 fail:** one limitation line. **If idea 1 separates the theories:** a short, cheap mechanism result, after
  more seeds. **If kick + repair beats warmup on three seeds:** a method claim, which is unlikely by the 22 January deadline.
- prereg-v3 and the RML block come first. This work must not delay them.

Judgment odds, not calculated: idea 1 gives a clear answer 1 in 3; idea 2 gives a usable size 1 in 4; idea 3 shows a real
spike benefit 1 in 6; kick + repair beats warmup 1 in 6.

## Still to do
Read 2609.18314, 2604.14108, 2311.15051, 2306.04815 and 2406.09405 end to end; citation searches on each "not found"; have the
Reviewer check the math in ideas 2 and 3 before any code.

## More ideas, 19 Dec (5 and 6 approved for one seed, 7 not approved; nothing built)
Search boundary: 11 arXiv abstract queries (most returned nothing or were off topic; the last three returned nothing and may
have failed) and three abstracts read. "Not found" is not "new".

**A rival the paper must cite: [2608.20442](https://arxiv.org/abs/2608.20442).** Its abstract treats weights and optimizer moments as one state,
transplants m alone, and shows that m causally carries a past perturbation into later training. That overlaps our w/m/v
swap measurement. What may still differ: loss spikes, v, bitwise twins and repair. Read it in full before any
"first to separate w, m and v" wording goes in the paper.

### 5. Swap ceiling: can any memory repair make a planned spike pay? (best next step)
At the repair step, keep the kicked run's weights but give it the clean twin's m and v. This is an oracle reference, not a
usable method. A second arm does the reverse: clean weights with the kicked m and v, which prices the memory damage alone.
- **Reading:** if the first arm does not beat smooth LR by 0.0047 nats at +500, drop memory repair for planned spikes at
  this setting. It is strong evidence, not a strict bound: another repair could by chance do better than clean memory.
- **Novelty:** low as a technique (2608.20442; our own swap measurement). Its value is an early stop.
- **Cost:** 2 arms x 500 steps x 2 fork points = 2,000 steps, about 0.021 GPU-h.

### 6. Keep the weights, put the old memory back
Save m and v before the kick; at the repair step restore both and keep the kicked weights. This is the simplest rival to our paired repair.
- **Kill for our repair:** it does not beat this by more than 0.0047 nats. Then the simple version is the method.
- **Novelty:** low; a needed baseline. **Cost:** 1,000 steps, about 0.011 GPU-h.

### 7. Tap test as an early warning for natural spikes [S]
Many systems recover more slowly from small pushes as they near a tipping point. Raise the LR slowly until training spikes;
every 50 steps tap a fork and record how much the gap to its twin grows over 40 steps.
- **Pass:** the growth rises at least 50 steps before the spike, and earlier than gradient norm does. **Kill:** gradient norm warns as early.
- **Nearest work:** 2605.23476 gives a *computed* early-warning number, on two-layer networks. An *active* tap on exact twins: not found.
- **Novelty:** the highest of these three. **Cost:** about 900 steps, 0.01 GPU-h. One spike is an example, not a forecast score.

**Dropped:** shrinking weight norms to trigger a spike ([2607.21005](https://arxiv.org/abs/2607.21005) already gives the mechanism, and it needs scale-invariant weights).
**Order:** 5 and 6 with stage 1; 7 with stage 0. Together about 0.041 GPU-h. Judgment odds: 5 gives a clear stop or go 1 in 2; 7 beats gradient norm 1 in 5.
