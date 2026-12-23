# prereg-v3 results and deviations (MI300X, 2026-12-20 UTC)

Governing rules: `docs/prereg_v3.md` at tag `prereg-v3` (1315095). That file is frozen and was not edited. Evidence:
`results/mi300x_2026-12-19/prereg_v3/` (raw) and `results/mi300x_2026-12-19/score_v3/` (scores). One MI300X. Seeds 1
to 7, proxy model, `corrupt_batch`, width 1. Seed 0 is excluded from every test, as the plan says.

**Bottom line.** All five primary predictions pass, on seven seeds that had not been run before.
- **Realistic dose (c = 1):** the real spike leaves no lasting damage (mean +0.0004 nats, well inside ±0.01). Clearing
  `v` after it does harm, by more than 0.01 nats in every seed.
- **High dose (c = 10 and 30):** the damage a spike writes into `m` is mostly cancelled by the damage it writes into
  `v`. So undoing `v` alone is worse than doing nothing.
- **No fix clearly helps at the real spike,** because there is no lasting damage to repair. RML-2 as built makes the
  loss worse in every seed.

P4's second half passed only just (p = 0.0234 against 0.025, with one seed of the wrong sign).

## Primary verdicts, as frozen

One-sided α = 0.025. The exact test's smallest possible p with seven seeds is 0.0078.

| ID | Prediction | Mean over seeds | 95% bootstrap interval | Test | Verdict |
|---|---|---|---|---|---|
| P1 | No lasting damage from the real spike | +0.00044 | [−0.00087, +0.00136] | 95% interval [−0.00102, +0.00191], inside ±0.01 | **Pass** |
| P5 | Clearing `v` does harm | +0.148 beyond the 0.01 margin | [+0.114, +0.180] | p = 0.0078 | **Pass** |
| P2 | Undoing `v` alone is worse than nothing | +0.0190 (worst of 4 cells) | [+0.0151, +0.0227] | p = 0.0078 | **Pass** |
| P3a | `v` cancels over half of `m`'s damage (π(10) − 0.5) | +0.304 | [+0.251, +0.327] | p = 0.0078 | **Pass** |
| P3b | More so at the higher dose (π(30) − π(10)) | +0.084 | [+0.061, +0.099] | p = 0.0078 | **Pass** |
| P4a | `m`'s damage grows like dose squared (slope) | 2.08 | [2.01, 2.15] | 95% interval [1.98, 2.18], inside [1.5, 2.5] | **Pass** |
| P4b | The total grows slower than dose (1 − slope) | +0.213 | [+0.025, +0.316] | p = 0.0234 | **Pass, only just** |

| Per seed | s1 | s2 | s3 | s4 | s5 | s6 | s7 |
|---|---|---|---|---|---|---|---|
| P1 | +0.00174 | +0.00037 | +0.00167 | +0.00198 | +0.00074 | −0.00141 | −0.00200 |
| P5 | +0.192 | +0.111 | +0.158 | +0.080 | +0.179 | +0.106 | +0.209 |
| P2 | +0.0177 | +0.0191 | +0.0210 | +0.0116 | +0.0242 | +0.0124 | +0.0268 |
| P3a | +0.306 | +0.301 | +0.335 | +0.309 | +0.332 | +0.202 | +0.345 |
| P3b | +0.036 | +0.062 | +0.092 | +0.080 | +0.116 | +0.099 | +0.100 |
| P4a | 2.056 | 2.245 | 2.024 | 2.137 | 2.056 | 2.148 | 1.910 |
| P4b | +0.119 | +0.276 | +0.356 | +0.255 | +0.436 | −0.181 | +0.227 |

In seed 6 the total damage grew faster than the dose at step 1800 (slope 1.18; 0.74 at step 1000), so P4b
rests on the other six seeds.

## Effects (val loss at step 1999 − clean run, nats, mean over 7 seeds)

| Step | c | none | undo-m | undo-v | undo-m+v | cooldown |
|---|---|---|---|---|---|---|
| 1000 | 1 | +0.00107 | +0.00491 | +0.00031 | −0.00047 | −0.00011 |
| | 10 | +0.01101 | +0.00602 | +0.02997 | +0.00082 | +0.02347 |
| | 30 | +0.02134 | +0.01289 | +0.19278 | +0.00074 | +0.06020 |
| 1800 | 1 | −0.00019 | +0.00011 | +0.00012 | +0.00016 | +0.00241 |
| | 10 | +0.01109 | +0.00488 | +0.04799 | −0.00013 | +0.02484 |
| | 30 | +0.02341 | +0.00899 | +0.70262 | −0.00005 | +0.06947 |

"None" is the planted arm `Px<c>`. At c = 1 it matches the real spike B0 to within 1e-6 nats in every seed. Undoing both
`m` and `v` at the spike step (an oracle, with the clean gradient known) removes nearly all the damage at c = 10 and 30.

## Secondary (no pass or fail weight)

- **S1, π depends on the dose and not on β2: not testable.** None of the 27 dose pairs matched within a factor of 2 in
  every seed. Matching on the seed mean instead would admit one pair (β2 = 0.95 at c = 1 against β2 = 0.999 at
  c = 70.7). That pair would not support S1: π differs by 0.82 and 0.56 in two seeds (limit 0.15) and is undefined in
  the third.
- **S2, π against β1 (c = 10, step 1800, 3 seeds):** 0.893 at β1 = 0.8, 0.877 at 0.9, 0.862 at 0.95. π falls as β1
  rises, the order the hand theory gives. Seed 0 had shown the opposite at step 160.
- **S3, SPAM's cost comes from its reset (read at step 1998, horizon 999, as the plan sets):** `Bspam_reset` ends
  +0.0231 nats above `Bspam_clip`, bootstrap interval [0.0204, 0.0260], positive in all 7 seeds. At step 1999, the step
  the repair battery below uses, it is +0.0259, also positive in 7 of 7. By the plan this carries no claim.

**v2's rules on seeds 1 to 4 (H-A2: seeds 1 to 3):**

| ID | Holds in |
|---|---|
| H-A, damage above the floor | 4 of 4 |
| H-A2, larger for β1 = 0.95 than 0.8 | 2 of 3 |
| H-B, undo-v worse than none at every dose | 1 of 4 |
| H-C, memory share ≥ 0.5 at every dose | 2 of 4 |
| H-D, cooldown | "coordinate-selective" in 4 of 4 |
| H-E, RML closes ≥ 80% where skip closes ≤ 20% | 0 of 4 |
| H-F, RML-sel within 1σ of RML-full | 0 of 4 |

H-B, H-C, H-E and H-F include c = 1, where the damage is close to zero and a ratio means little.

## Repair battery at the real spike (c = 1, lag 3)

Fix minus doing nothing, in nats, at step 1999 (S3 above is read at step 1998), mean over 7 seeds. At step 1999 the
SPAM rows include SPAM's reset on the last step: full SPAM injected at step 1000 is +0.0292 here and +0.0265 at step
1998. Below zero means the fix helped. In brackets: how many of the 7
seeds it helped. Descriptive only.

| Arm | step 1000 | step 1800 |
|---|---|---|
| RML-full (`RML@3`) | −0.0001 (4) | −0.0004 (3) |
| RML-sel (`RML-sel@3`) | +0.0009 (3) | −0.0003 (4) |
| RML-cool (`RML-cool@3`) | +0.0004 (3) | +0.0033 (1) |
| RML-2 (`RML2`) | **+0.0300 (0)** | **+0.0087 (0)** |
| RML-2, window (`RML2@win`) | −0.0003 (3) | −0.0001 (3) |
| skip-step, oracle timing | −0.0014 (6) | −0.0001 (4) |
| skip-step, detector timing | +0.0000 (4) | +0.0010 (3) |
| skip the batch and clip tighter (`Bs`) | +0.0010 (2) | +0.0028 (2) |
| reset `m` and `v` once (`Bg`) | −0.0000 (4) | +0.0057 (0) |
| rollback | +0.0002 (2) | +0.0002 (2) |
| rollback k | +0.0074 (0) | +0.0066 (0) |
| set `v` to zero, keep `m` (`Bvreset`) | +0.1580 (0) | +1.1436 (0) |
| SPAM | +0.0292 (0) | +0.0034 (0) |
| SPAM, clip only | +0.0019 (0) | +0.0002 (0) |
| SPAM, reset only | +0.0279 (0) | +0.0031 (0) |
| ZClip | −0.0000 (4) | −0.0000 (4) |
| AdaGC | +0.0082 (0) | +0.0054 (1) |

SPAM and AdaGC ran with default settings and were not tuned here. No arm tests plain clipping alone; v2's note calls `Bg`
"clip", but in the code it is a one-time reset of `m` and `v`. The largest mean gain, 0.0014 nats, is below the
0.01-nat practical size and below ordinary data-order variation (next section).

## How big is big

The 1-ulp floor is tiny: median SD 2.3e-8 nats, largest wobble 4.3e-5 (seed 4, step 1000). No arm is "within chaos", so
passing that floor says little. v2 measured ordinary data-order variation at SD 0.0047 nats (seed 0, step 1800 only). In
that unit the c = 10 damage is about 2.4σ and the c = 30 damage about 4.5 to 5σ; the real spike's is about 0.1σ.

## Checks

- **Scored twice.** The scorer is `research/analysis/prereg_v3.py` (md5 `1b29b86c…`). A separate
  script, `score_v3/rescore.py`, shares no code with it. All 7 per-seed values agree within 1e-9 for P1 to P5 and S3,
  and every verdict is the same.
- **Runs.** 55 jobs, 0 failed. The second script checked 49 run folders (commit, clean tree, flags against the plan,
  finite losses, step counts, exact replay of the clean run, clean run within 0.3 nats of seed 0's): 0 problems. The 6
  floor-curve folders carry the same clean commit stamp and hold only finite numbers.
- **G0:** Δ = 0 in process and across processes. No seed was excluded. No arm diverged.
- **Repeat.** Side jobs re-ran 19 of the repair arms at both steps on seeds 1 to 3 from another
  commit (60fcb8f). All 114 end-of-run losses are identical to every digit.

## Deviations and choices

1. **Cost rule.** Seed 1 took 1,560 s, so seven seeds would take 10,920 s against the 21,600 s limit. Seven seeds ran.
2. **Where it ran.** Directly on an MI300X box, not through Exea Reserve. Other jobs shared the GPU. The replay check and
   the repeat above show that sharing did not change the numbers.
3. **Scorer readings R1 to R18** fill gaps in the frozen text and are written in the scorer's header. They were fixed
   before the results were opened. They include a stand-in loss of ln(50304) for a diverged arm, a cap at that value, and
   "undefined" for any ratio built on a stand-in. **No arm diverged, so none of these three was used.**
4. **SPAM's clock.** v2's `Bspam` at step 1000 ran on the old clock, at about 1% learning rate at the spike
   (`start=0` reproduces it). v3's SPAM arms use the fixed clock (PR #43), so the two are not comparable there.
5. **v2's H-D** skips cells with d < 2 here, as H-B and H-C do. v2's note scored it at every dose.

## Limits

- One small model and one kind of spike. Nothing here shows the same holds at a larger scale or for natural spikes.
- P1 says a single real spike leaves no lasting damage in this setup. It does not say spikes are harmless in general.
- The high doses (c = 10, 30) are planted, not natural.
- Every run had the global gradient clip on (`grad_clip = 1.0`, the pilot config). So the real spike (c = 1) reached
  Adam already clipped to norm 1.0, and "no lasting damage" holds with clipping on; nothing here tests a run without
  it. The planted doses are added after the clip (c times the clipped spike's extra gradient), so the clip does not
  limit their size.
- P4b depends on a narrow margin, and S1 could not be tested.

GPU time: prereg-v3 took 22:46 to 05:15 UTC, 6.5 hours, beside other jobs. Its own share was about 4.6 hours [estimate].
