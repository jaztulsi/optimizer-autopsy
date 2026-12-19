# Phase 5: Area Chair review and the top three

19 Dec 2026. **No experiment has been run.** Scores are my judgement, written as a hostile reviewer. "Not found" means
not found in the searches done (arXiv API and web search, abstracts and titles unless stated).

## The review

Scores are out of 10: conceptual novelty (N), mechanistic clarity (M), falsifiability (F).

| Claim | N | M | F | Closest work, and overlap | Verdict |
|---|---|---|---|---|---|
| **C1 Isochron dating** | 8 | 9 | 10 | 2612.11735 (rebuild m, keep v), 2610.03940 (history by gradient age, but given logs), 2606.19367 (recover updates from weight checkpoints), silent-corruption detectors (2604.00726, 2608.30769), Biswas OPT 2026 (protection readable from two state snapshots). None dates a shock from one checkpoint. **Low** | **Keep, #1** |
| **C2 Blind step** | 7 | 9 | 10 | Kovacs and Mpemba effects (physics only). Ratio detectors exist, but no dose-free age was found for them. **Low** | **Keep, #2** |
| **C7 Shock-null erasure** | 6 | 9 | 9 | Centered RMSProp is the special case R = 1. EMA inversion (2612.11735) goes the other way and needs the log. No age-dependent null was found. **Low to medium** | **Keep, #3** |
| C6 Payment plan | 3 | 9 | 10 | The same ceiling, 5.84η, is K7 in our own PLAN_V8 §5 (Patitucci & Mokhtari 2602.10204, Thm 3.3). **High** | Kill: found after the first draft, which ranked it #3 |
| C5 Laplace timeline | 6 | 7 | 8 | AdEMAMix 2409.03137 and 2306.01423 already keep several averages. Ours only adds the inversion. **Medium** | Drop: C1 gets the age from the two averages Adam already has |
| C4 Training scar | 5 | 4 | 6 | 2608.15976 (states alike now, different under later training), 2611.28830, our own vaccination idea. **High** | Kill |
| C3 Antidote in the queue | 6 | 5 | 6 | Data ordering attacks (Shumailov 2021), GraB 2205.10733, CD-GraB 2302.00845. **Medium** | Kill: needs gradients of future batches, and the leverage fades in about 20 steps at β2 = 0.95 |

### Disguise check

| Is it secretly… | C1 | C2 | C7 |
|---|---|---|---|
| clipping or a threshold? | No. It limits nothing and fires on nothing. | No. It shows when thresholds on ratios cannot work. | No. It is applied to every coordinate with the same formula. It only needs an age. |
| SAM, Lookahead, Sophia, Muon, Lion? | No update rule is changed. | No. | Close to centered RMSProp, which is the same formula at one age only (τ = 11 at β2 = 0.999). |
| rollback or RML? | RML subtracts what it logged. This reads what was never logged. | No. | No. RML needs the logged gradient. This needs only the age. |

### The hardest objections, answered honestly

1. **"C1 is one line of algebra."** Yes. So is radiometric dating. The value is that it removes a requirement (a log, a
   detector or a saved v̄) that every repair method has today. If it fails on a real model, the claim is dead.
2. **"For repairing v you don't need the date. Just re-estimate v from fresh gradients."** Correct, and the script
   includes that arm (`fresh_gradients_only`). I expect it to win on v. The date is needed for naming the bad batch,
   for the size h on each coordinate, and for the weight push, which fresh gradients cannot give.
3. **"Real gradients are not independent."** They have persistent means and the spike changes later gradients. Both
   bias the date. κ must be calibrated on healthy layers, and a frozen-gradient arm separates the two causes.
4. **"C2 only holds in RMS over many coordinates."** Correct, and that limits it: the shape of the m/√v distribution still
   shows the shock at that age (kurtosis near 1, healthy near 3). The blind spot is in size-based detectors only.
5. **"C7 loses to a few fresh batches."** Probably, and the script measures both (`shock_null` against
   `fresh_gradients_only`). Its use is on archived checkpoints, or when new gradients are not available.

---

## The top three

### 1. Isochron dating: one checkpoint names the step that poisoned it

**Claim.** From one saved Adam checkpoint and a few fresh batches, with no log of any kind, the slope of (m² − κσ²)
against (v − σ²) gives the age of a past shock to ±1 step, for shocks up to about 50 steps old (z = 100, 10⁵
coordinates, β2 = 0.95).

**Why it is new to the project.** RML-1 needs `log`, RML-2 needs a quarantine buffer, the localizer needs v̄, and W4
needs the g² stream. This needs none of them.

**Smallest real test.** Use the spiked snapshots the harness already saves. Date each one blind and compare with
`inject_step`. This costs a few forward and backward passes per snapshot and no training.

**Kill rule.** Dead if the median error is over 2 steps at ages 0 to 20 on the proxy model, or if clean checkpoints
produce a date.

### 2. The blind step: at age 8.4 a spike of any size looks healthy

**Claim.** The RMS step size |m|/√v of shocked coordinates crosses its healthy value at age 8.4 (β2 = 0.95) or 25.0
(β2 = 0.999), whatever the size of the spike. Detectors and recovery checks based on that ratio are blind there.

**Smallest real test.** Plot the ratio against age for the existing dose sweep. No new training if m and v were saved
at several ages; otherwise one short fork per dose.

**Kill rule.** Dead if the crossing age moves by more than 2 steps between doses of 10σ and 100σ.

### 3. Shock-null erasure: Adam already stores what is needed to clean v

**Claim.** Given only the age of a shock, σ̂² = (v − m²/R)/(1 − κ/R) with R = (1−β1)²/(1−β2) · (β1²/β2)^τ cancels it from
v for any size, with no log, no v̄ and no new gradient. It is impossible at the age in claim 2.

**Smallest real test.** Apply it to the spiked snapshots the harness already saves and compare with the clean twin's v.

**Kill rule.** Dead if it removes less than 70% of the v error at age 0 and β2 = 0.95, or if the error shows no pole near
age 8.4.

**How the three fit together.** They share one condition. ρ = β1²/β2 < 1 makes the clock in claim 1 run, puts the
crossing in claim 2 at a finite age, and sets the ratio R that claim 3 cancels with. Claim 1 supplies the age claim 3 needs.

## Proof of concept for #1

`isochron_poc.py` injects one corrupted batch into a small regression model and compares a clean twin, vanilla AdamW,
and the repo's own RML-1 undo. It checks:

1. the date at ages 0, 2, 4, 8, 16 and 24 is within ±1 step;
2. the shock signal is present after vanilla AdamW and gone after RML-1, which has the log;
3. the weight push predicted from the checkpoint matches the measured one within 25% at age 4;
4. the blind step lands within one step of 8.4 for shocks of 30, 100 and 300σ.

**Status: lint-clean, not run.** Project rules allow no Python on this Mac. It needs torch on a CPU and no data, so CI
or the MI300X box can run it from the repo root:

```bash
python -m explore_novel_claims.isochron_poc
```
