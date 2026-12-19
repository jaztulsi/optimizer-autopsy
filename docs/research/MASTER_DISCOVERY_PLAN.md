# Master discovery plan

19 Dec 2026. One document for the three research tracks: Job A (forensics without logs), Job B (hidden memory) and Job C
(Muon). Sources: [tracks/job_a](tracks/job_a), [tracks/job_b](tracks/job_b), [tracks/job_c](tracks/job_c). The governing plan is
still [PLAN_V8.md](../../PLAN_V8.md).

**How sure are we?** Every claim below was derived by hand first. Since then it has been tested on simulated numbers and on a
toy GPT (1 layer, 16 dimensions, synthetic data, CPU). **Nothing has been run on the proxy model, a 124M model or a GPU.**
"New" means "not found in the searches done"; most papers were read as abstracts.

| Claim | Simulation | Toy GPT (CPU) | Real model |
|---|---|---|---|
| A1 Isochron dating | Holds, within 1 step | Holds while the spike is large and recent; no false dates in 200 held-out clean states | Not run |
| A2 Blind step | Holds at every dose tried | 9 and 11, predicted 8.4 | Not run |
| A3 Shock-null erasure | Holds | Cleans v, but **harmful alone**; works with a momentum reset | Not run |
| B1 Refocusing | Holds in the linear model | **No echo at the predicted time** (0 of 3) | Not run |
| B2 Jet lag | Not built | Not built | Not run |
| C1 Muon's hidden denominator | Holds | Stall seen at a very large spike | Not run |

---

# Part 1. Plain-English reference

**The setting.** A model learns in small steps. The optimizer (Adam) keeps two running notes for every weight: `m`, the
recent direction, and `v`, the recent size of the gradients. A loss spike is one bad step. It moves the weights and also
leaves marks in both notes, so the next steps are wrong too.

## Job A: forensics without logs

**Isochron dating: when did the spike happen?** After a spike, both notes fade, but at different speeds. The ratio between
the two leftovers depends only on how much time has passed, not on how big the spike was. So one saved checkpoint and a few
fresh batches give the step of the spike, with no log. Geologists date rocks this way, from two elements that decay at
different speeds. It gives the step to about ±1 while the spike is recent, not a guaranteed exact step.
Normal training also leaves small leftovers, so the method answers "no spike" unless both are well above normal. The price: a
small or old spike gets no date.

**Blind step: when does the damage hide?** Right after a spike, the typical step size |m|/√v is too big. Later it is too
small, because v forgets more slowly. In between it passes through its normal value. That happens about 8 steps after the
spike with β2 = 0.95 and about 25 steps after with β2 = 0.999, for any spike size. A detector that watches only this ratio
sees nothing then, although both notes are still damaged. A detector that looks at m or v alone, or at the spread across
weights, is not fooled.

**Shock-null erasure: cleaning v without a log.** If the age of the spike is known, `m` tells how much of `v` came from it, and
that share can be subtracted. It cannot work at the blind step, where the spike and healthy noise look the same. The tests
added a warning: cleaning v while leaving the spike in m makes things worse, because v was holding the bad momentum back.
Clean m in the same step.

## Job B: hidden memory

**Spin-echo refocusing (selected idea): a healed spike that comes back.** A spike sets many parts of the model swinging, each at
its own speed. Soon they are out of step and cancel, so the model looks healed. A small learning-rate pulse p steps after the
spike should bring them back in step at about 2p + 1. The return would show that the spike is still stored. Doctors use the same
trick in MRI scans. **Status: this works in the simplified equations, and it did not appear in the toy GPT.** It is an open question,
not a proven effect.

**Jet lag (runner-up): weights in different time zones.** A spike makes v too large for some weights, so those weights move
slowly for a while. They are late, not wrong. If most of the difference to a clean run is lateness, the right repair is to
let them catch up. (The request described jet lag as m and w falling out of phase. The original idea is about weights falling
behind each other, and that version is kept here.)

## Job C: Muon, the newer optimizer

**Muon's hidden denominator.** Muon tries to move equally in every direction. First it divides the whole momentum matrix by
one number, its total size. One spike makes that number huge, so all healthy directions shrink. Muon's next stage can enlarge
them only about 485 times. If the spike is larger than that allows, the healthy directions stall until it fades.

**Stall threshold.** A spike stalls training when it is about 485 / √(matrix width) times the size of the healthy momentum. For
width 192 that is 35 times, and for width 4096 it is 7.6 times. The formula predicts that larger models stall on
smaller spikes. This has been checked on simulated matrices, not on large models.

**The fix.** Lift the spike out of the matrix, treat the healthy rest on its own, then put the spike back at normal size
("deflate") or drop it ("cut"). It does nothing when there is no stall.

---

# Part 2. Technical blueprint

Adam: m ← β1 m + (1−β1) g, v ← β2 v + (1−β2) g², w ← w − η m/(√v + ε). σ² is the healthy E[g²] of a coordinate and h = zσ the
spike. Age τ = 0 is the state right after the spiked step. Bias correction is ignored.

## A1. Isochron dating

Healthy gradients that are independent with zero mean give E[v] = σ² and E[m²] = κσ², with **κ = (1−β1)/(1+β1)** (0.0526 at 0.9).
After a spike of size h, dropping cross terms that average out:

    E[v]  − σ²  = (1−β2) β2^τ h²
    E[m²] − κσ² = (1−β1)² β1^(2τ) h²

Their ratio has no h in it:

    R(τ) = R₀ ρ^τ,   R₀ = (1−β1)²/(1−β2),   ρ = β1²/β2
    τ̂ = ln( Σ(m² − κĝ²) / Σ(v − ĝ²) / R₀ ) / ln ρ                              (A1)

ĝ² is the mean squared gradient of a few fresh batches at the checkpoint. The clock runs when ρ < 1, so β1² < β2. Values: R₀ = 0.2
and ρ = 0.853 at β2 = 0.95; R₀ = 10 and ρ = 0.811 at β2 = 0.999.

**Threshold.** A clean run shows some excess too, because gradients drift. So a date is given only if both excesses pass T times the
healthy level, with T = 2 (`MIN_EXCESS`):

    E[m²]/(κσ²) − 1 > T   and   E[v]/σ² − 1 > T
    smallest spike:   z > √(T/(1−β2))  =  6.3 at β2 = 0.95,  45 at β2 = 0.999
    oldest age:       τ_max ≈ ln( z² (1−β1)² / (Tκ) ) / (−2 ln β1)  =  11, 21, 32 steps for z = 10, 30, 100

Here z is the RMS spike size over all the coordinates used.

The weight push already made, in units of η, from the checkpoint alone:

    ĥ = |m| / ((1−β1) β1^τ),  x = (1−β2) ĥ²/ĝ²,  push = (ĥ/ĝ) Σ_{j=0..τ} (1−β1) β1^j / √(1 + x β2^j)      (A2)

```
date(checkpoint, batches):
    g2 = mean over batches of grad(w)^2
    dm, dv = sum(m^2 - kappa*g2), sum(v - g2)
    if dm <= T*kappa*sum(g2) or dv <= T*sum(g2): return "no spike that can be dated"
    return log(dm/dv/R0) / log(rho)
```

**Kill rule.** Dead if the median error is over 2 steps at ages 0 to 20 on the proxy, or if clean checkpoints produce a date. Set T on
the proxy's own clean checkpoints first, and test on others.
**Limits.** Real gradients have persistent means and the spike changes later gradients; both bias the date. To repair v alone, a few
fresh batches do as well; the date is needed to name the bad batch and for (A2).

## A2. Blind step

Shocked coordinates have RMS |m|/√v at its healthy value √κ when R(τ) = κ, whatever h is:

    τ* = ln(κ/R₀) / ln ρ  =  8.4 at β2 = 0.95,  25.0 at β2 = 0.999  (β1 = 0.9)                    (A3)

```
hidden(m, v, g2, age):                        # g2 from fresh batches, age from A1
    looks_normal = | sum(m^2)/sum(v) - kappa | is small
    still_hurt   = sum(v) / sum(g2) is well above 1
    return looks_normal and still_hurt        # expected near age tau*
```

**Kill rule.** Dead if the crossing moves by more than 2 steps between doses of 10σ and 100σ. **Limit.** It holds for the RMS
over many coordinates. The shape still shows the spike: kurtosis near 1 against about 3 for healthy noise.

## A3. Shock-null erasure

Take m²/R(τ) from v so that the h² terms cancel, then rescale the healthy part:

    σ̂² = max(0, (v − m²/R) / (1 − κ/R)),   R = R(τ)                                               (A4)

```
repair(m, v, age):
    R = R0 * rho^age
    if R is close to kappa: wait              # blind step: spike and noise cannot be told apart
    v <- max(0, (v - m^2/R) / (1 - kappa/R))
    m <- 0                                    # in the same step, always
```

The pole at R = κ is the blind step. Centered RMSProp is the special case R = 1. **Kill rule.** Dead if it removes less than 70% of
the v error at age 0 with β2 = 0.95, or shows no pole near 8.4. **Use.** Set m to zero in the same step. With m left spiked, v is
no longer large enough to hold it back, and the next step is huge (see the results).

## B1. Refocusing

Freeze the preconditioner. A mode with sharpness e = ηψ and deviation y from its twin, c = (1−β1)e:

    y_{t+1} = (1 + β1 − c) y_t − β1 y_{t−1},   roots √β1 e^{±iω},   cos ω = (1 + β1 − c)/(2√β1)         (B1)
    y_t = y_1 β1^((t−1)/2) sin(ωt)/sin ω,   y_1 = −(1−β1)u for a kick u                                  (B2)

A mode rings only if 0.026 < e < 38 (β1 = 0.9). The sum over modes fades quickly; each mode fades at √β1 per step. In step p use
η(1+ε). The extra displacement is s = ε(y_{p+1} − y_p) and evolves as

    d_{p+1+k} = s β1^(k/2) [cos ωk + B sin ωk],   B = (cos ω − √β1)/sin ω                                (B3)

s oscillates in ωp, so the product holds a part in ω(p−k) with the same phase for every mode at k = p. **All modes add up again at
t = 2p + 1**, index 2p in the code. Height: ε c/(2√β1 sin ω) of the free amplitude, times β1^p (0.53, 0.35, 0.23 at p = 6, 10, 14).
Flipping the sign of m at step p is a stronger pulse.

```
snapshot S; check the noop gate: max|delta| == 0;  g = gradient at S
for arm in clean, kick, pulse, both:              # same batches
    fork from S;  step 0: if kick, g <- (1+s) g;  step p: if pulse, lr <- (1+eps) lr  (or m <- -m)
    a_arm[t] = g . (w_t - w_0)
echo = (a_both - a_pulse) - (a_kick - a_clean);   report argmax |echo| after p
```

**Repair version, "refocus then cut".** At step p reverse the spike's part of m, m ← 2m_clean − m. At step 2p − 2 subtract from w the
single direction P∘kick, P = 1/√v, with one fitted number. As built it needs the clean twin, so it is an upper bound and not a
usable method.

**Controls.** ε = 0 and kick = 0 give exactly zero; one mode, or β1 = 0, gives no return. Undoing m before the pulse is not a
useful control, because it hardly changes the echo. **Kill rule.** Dead on the proxy if the peak is not at 2p ± 2 in at least two
of p = 6, 10, 14. **Risks.** Too little spike energy in ringing modes, batch noise, chaos.

## B2. Jet lag (runner-up)

A coordinate with v inflated by x = (1−β2)z² loses

    lag = Σ_t (1 − 1/√(1 + x β2^t)) steps                                                                (B4)

```
for group in parameter groups:
    for t in saved steps:
        s[t] = argmin_s || w_spiked(t) - w_clean(s) ||      # s may fall between steps
        left = || w_spiked(t) - w_clean(s[t]) || / || w_spiked(t) - w_clean(t) ||
    report t - s[t] (the lag) and left (what lag does not explain)
```

Test: for each parameter group find the shift s that minimises ‖w_spiked(t) − w_clean(s)‖ and report how much distance is left. If
little is left, the damage is delay. It needs only saved snapshots from two forks. Not built.

Other Job B ideas: dark memory was dropped; linked blocks, conservation of poison and the yoked control were killed as claims.
Job A also killed or dropped four: the antidote in the queue, the training scar, the Laplace timeline and the payment plan.

## C1. Muon's hidden denominator

Muon takes X₀ = M/‖M‖_F and five times X ← 3.4445X − 4.7750XXᵀX + 2.0315(XXᵀ)²X. A small singular value grows by at most
3.4445 per step, so by **3.4445⁵ ≈ 485** in total. With healthy momentum of norm 1 and a flat spectrum over r directions, each healthy
singular value is 1/√r. A spike of norm z makes it enter as 1/(z√r), so it cannot reach 1 when

    z > z* = 485/√r                                                                                      (C1)
    c* ≈ z*/√(1−β²)  in units of the gradient norm                                                       (C2)
    stall length ≈ ln(z/z*)/ln(1/β)  steps                                                               (C3)

| r | 192 | 1024 | 4096 | 7168 |
|---|---|---|---|---|
| z* | 35 | 15 | 7.6 | 5.7 |
| c* at β = 0.95 | 112 | 49 | 24 | 18 |

At the proxy's β1 = 0.9 and r = 192, c* is about 80. Example of (C3): z = 100, r = 1024, β = 0.95 gives 37 steps.

```
U, T = top-k left space of M;  R = M - U T
lift = 485 * ||R||_F / (sqrt(r) * ||M||_F)
if lift >= 1: return NewtonSchulz(M)                      # identical to Muon
deflate: return NewtonSchulz(R) + U * polar(T)            # spike kept at size 1
cut:     M <- R; return NewtonSchulz(R)                   # spike dropped
```

Fewer Newton-Schulz steps imitate a wider model on the proxy: r = 192 with 3 steps has z* ≈ 3. **Limits.** Ordinary clipping prevents
most stalls. A momentum reset is the strongest cheap rival. k = 1 misses a spike of rank 2 or more. A stall is lost progress, so lasting
damage may be small. Real spectra are not flat. **Prior work to credit and read in full first:** Musec 2609.11655, SPECTRA 2603.14315,
TrasMuon 2602.13498, 2612.10927, 2606.04058 and the project's own idea #20. Novelty is about 6 out of 10, by our own scoring.

## Job B, Phase 6: the head-to-head

`research/autopsy/head_to_head.py`, run inside `research/tests/test_head_to_head.py` on a CPU, 19 Dec 2026 (torch 2.8.0). Toy GPT, one
trunk and one seed, spike at step 60, forks of 30 steps, β = (0.9, 0.95), global clip off. The spike is Gaussian noise of c times each
tensor's gradient norm. Noop gate: **max|Δ| = 0** at both doses, and a repeated run gave identical losses in every arm.

*Gap* is the summed loss difference to the clean twin over 30 steps (lower is better; below zero is better than the twin, and gaps of a few
hundredths are small at this scale). *v error* is measured one step after the repair and *w error* at the end, both relative to the twin.

| Arm | Needs | gap, c=10 | v err | w err | gap, c=100 | v err | w err |
|---|---|---|---|---|---|---|---|
| No defence | | +0.0419 | 6.9 | 0.115 | +0.1078 | 678 | 0.161 |
| **RML undo (m, v)** | the log | −0.0017 | 0.004 | **0.011** | +0.0012 | 0.009 | **0.015** |
| ZClip | running statistics | −0.0144 | 0.118 | 0.061 | −0.0170 | 0.116 | 0.062 |
| SPAM | running | +0.0419 | 6.9 | 0.115 | +0.1055 | 142 | 0.159 |
| v reset | the step | **+16.32** | 0.95 | 9.62 | **+265.8** | 0.95 | 1441 |
| m and v reset | the step | −0.0551 | 0.95 | 0.112 | −0.0475 | 0.95 | 0.114 |
| Shock-null, v only | the step | **+0.43** | 1.27 | 12.8 | **+34.5** | 12.1 | 685 |
| Shock-null + m reset | the step | −0.0087 | 1.27 | 0.080 | −0.0035 | 12.1 | 0.096 |
| Refocus then cut (oracle) | the clean twin | −0.0056 | 6.9 | 0.069 | +0.0032 | 678 | 0.109 |

**Forensics on the same runs**

| True age | 0 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Dated age, c = 10 | 0.03 | 2.06 | 4.06 | 8.34 | none |
| Dated age, c = 100 | −0.00 | 2.00 | 4.01 | 8.01 | 16.03 |
| Clean twin (should be none) | none | none | none | none | none |

- Before the threshold, age 16 gave 12.53 at c = 10 and a false 4.10 on the clean twin.

**Threshold check, 19 Dec 2026.** Same toy GPT, β2 = 0.95, 20 trunks per set (10 seeds, spike at step 60 or 200), dense spikes. T was
chosen on seeds 100 to 109, where the smaller excess of a clean state reached 1.40 at most. It was then scored once on seeds 1000 to
1009, where that figure was 0.93:

| Held-out seeds | No threshold | T = 2 |
|---|---|---|
| Clean states given a false date | **86 of 200** | **0 of 200** |
| Spiked states dated (c of 10 to 100, ages 0 to 20) | 539 of 540 | 486 of 540 |
| Dates wrong by more than 2 steps | 29 | 2 |
| Median error, in steps | 0.09 | 0.07 |

| Trunks dated, of 20 | age 0 | 4 | 8 | 12 | 16 | 20 | 24 |
|---|---|---|---|---|---|---|---|
| c = 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| c = 10 | 20 | 20 | 20 | 6 | 1 | 0 | 0 |
| c = 30 | 20 | 20 | 20 | 20 | 20 | 19 | 1 |
| c = 100 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |

The ten clean states of one trunk are not independent, so 0 of 200 is closer to 0 of 20. T = 2 is a toy-GPT number, and β2 = 0.999
was tried on simulated noise only.

- Blind step: step 11 at c = 10 and step 9 at c = 100, against 8.4 predicted. The shift of 2 is at the edge of the kill rule.
- Echo peaks (kick 0.5 of the gradient), wanted at 12, 20 and 28: 32, 40, 31 for the LR pulse and 40, 32, 40 for the sign flip.
  **None is within 2 steps.**

**What this says, for this toy model only**

1. RML undo returns closest to the clean twin. None of the new repairs beats it, and it needs a log.
2. Shock-null plus a momentum reset ends closer to the twin than a full reset (0.080 against 0.112). It needs no log, but here it was
   told the step of the spike; using the date from A1 instead is untested. ZClip ends closer still.
3. Shock-null removed 82% and 98% of the v error, which passes its 70% rule. Used alone it does harm, like a v reset.
4. Isochron dating works on this GPT for large, recent spikes. With the threshold, held-out clean states no longer get a date, so the
   second half of its kill rule passes here. A spike 3 times the gradient norm is never dated.
5. Refocusing fails its own rule here. The rule is written for the proxy, so this is a warning and not the final verdict.

These numbers are from a model far too small to rank methods. The proxy comparison needs a GPU session:

```bash
python -m research.autopsy.head_to_head --cfg research/experiments/proxy/config.yaml --data DIR --inject 1000 --steps 300 --c 10 100 --out o.json
```

## How this sits beside the existing methods

[docs/novelty](../novelty) holds the project's own repair family: RML-1 (undo from a batch log), RML-2 (forecast-armed probation) and
RML-3 (appeal, tournament, ceiling). Nothing here changes them. Job A covers the case RML-1 cannot: no log. Job B asks whether a
healed run still holds damage. Job C moves to another optimizer. RML undo is the bar to beat in every comparison.

## Roadmap

| Order | Work | Where in PLAN_V8 | Needs | Stop if |
|---|---|---|---|---|
| 0 | prereg-v3 runs as frozen. Nothing here changes it | P1 | Jasraj's go-ahead | |
| 1 | Set the threshold T on the proxy's clean snapshots, then date saved spiked snapshots blind | P1, ICML 2027, exploratory | A few gradient passes per snapshot | A1 kill rule |
| 2 | Blind step from the dose sweep's m and v | P1, ICML 2027, exploratory | Saved states at several ages, else one short fork per dose | A2 kill rule |
| 3 | Head-to-head on the proxy, with shock-null + m reset as the log-free repair | P1, ICML 2027, exploratory | 1 trunk of 1,000 steps, and 12 forks of 300 steps per dose | Loses to ZClip and to the m and v reset |
| 4 | Echo at p = 6, 10, 14 | P1, ICML 2027, exploratory | 24 short forks | B1 kill rule; then drop it |
| 5 | Jet lag from two saved forks | P1, only if 1 to 4 leave time | Snapshots only | Most distance is left after the best shift |
| 6 | Muon stall: read the five papers, then `muon_bench` with 5 and 3 solver steps | T3, Paper 2 | 2 trunks of 1,000 steps, 78 forks of 300 steps | The momentum reset does as well |

The ICML abstract is due 14 Jan 2027 and the paper 22 Jan 2027 (AoE). Every run is an MI300X session that needs Jasraj's yes. Results from
rows 1 to 5 are exploratory, because they are not in `prereg-v3`. Job C stays out of the ICML paper.

## Where the code lives

| File | Holds | Test |
|---|---|---|
| `research/localizer/isochron.py` | A1, A2, A3 | `research/tests/test_isochron.py` |
| `research/autopsy/refocus.py` | B1: model and four-arm driver | `research/tests/test_refocus.py` |
| `research/autopsy/head_to_head.py` | Phase 6 comparison | `research/tests/test_head_to_head.py` |
| `research/repair/muon_deflate.py` | C1: Muon step, stall meter, deflate and cut | `research/tests/test_muon_deflate.py` |
| `research/repair/muon_bench.py` | C1: 13-arm comparison | same file |

The `tracks/` reports were written before any of this ran and still say "not run", and they use the old folder names. This document is newer.
