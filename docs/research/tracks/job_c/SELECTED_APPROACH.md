# Selected: Muon's hidden denominator

**Claim.** After one large gradient spike, Muon stops moving in its healthy directions for a time we can predict from the spike size, the matrix size and beta. Removing the spiked direction before the normalization ends the stall at once.

Status: derived and coded. **Not run.**

## 1. The mechanism

Muon turns its momentum M into a near-orthogonal step in two moves:

1. Divide by the Frobenius norm, X = M / ‖M‖_F.
2. Run five Newton–Schulz steps, X ← 3.4445 X − 4.7750 XXᵀX + 2.0315 (XXᵀ)²X.

A small singular value grows by at most 3.4445 per step, so by at most 3.4445⁵ ≈ 485 in all. Any direction that enters below about 1/485 cannot reach full size.

Take a matrix with r = min(m, n) healthy directions of equal strength, and a spike whose momentum is z times the healthy momentum's norm. Each healthy direction then enters at 1/(z√r). So:

| Quantity | Formula | Comment |
|---|---|---|
| Stall threshold | z* = 485 / √r | above it, healthy directions move at about z*/z of full speed |
| In gradient units | c* ≈ z* / √(1−β²) | about 3.2 z* at β = 0.95; assumes independent gradients from step to step |
| Stall length | ln(z/z*) / ln(1/β) | z = 100, r = 1024, β = 0.95: about 37 steps |

| r | 192 | 1024 | 4096 | 7168 |
|---|---|---|---|---|
| z* | 35 | 15 | 7.6 | 5.7 |
| c* (β = 0.95) | 112 | 49 | 24 | 18 |

**Bigger matrices stall on smaller spikes.** That is the scaling prediction. Real momentum spectra are not flat, so the weakest directions stall earlier than this and the strongest later.

## 2. Two kinds of damage, kept apart

- **Stall:** healthy directions lose training time. This is the new part.
- **Hijack:** the spiked direction keeps getting full-size steps while it stays in the momentum. Finite Newton–Schulz saturation on strong stale directions is already shown in [2612.10927](https://arxiv.org/abs/2612.10927), so this part is theirs.

The arms split them: `muon` has both, `deflate` has only the hijack, `cut` has neither.

## 3. The method

1. Find the top-k directions of M with three rounds of subspace iteration, started from M's largest rows (no random draw, so replays stay exact).
2. Let R be what is left. Compute the **lift** = 485 · ‖R‖_F / (√r · ‖M‖_F). Below 1, the healthy part is stalled.
3. If the lift is at least 1, do exactly what Muon does. No tuning constant is involved.
4. If it is below 1, orthogonalize R alone, then either
   - **deflate:** add the top directions back at size 1, or
   - **cut:** drop them and remove them from the momentum as well.

For an exact polar factor, splitting off singular directions changes nothing: polar(M) = polar(top) + polar(rest). So `deflate` only removes the finite-step error. The extra cost is a few matrix–vector products per matrix and step.

## 4. What is and is not new

| Piece | Status |
|---|---|
| Muon has loss spikes and outlier trouble | Known: Musec [2609.11655](https://arxiv.org/abs/2609.11655), TrasMuon [2602.13498](https://arxiv.org/abs/2602.13498) |
| Clip large singular values of the gradient or the momentum | Known: SPECTRA [2603.14315](https://arxiv.org/abs/2603.14315), Musec |
| Small singular values are under-orthogonalized | Known: [2606.04058](https://arxiv.org/abs/2606.04058) and others in the radar |
| "Does damage persist in Muon's momentum?" | Known: our own idea #20, `master-research/output/04_ideas_ranked.md` |
| A spike stalls the **healthy** directions through the Frobenius norm; threshold 485/√r; logarithmic stall length | Not found in the searches done |
| Deflation before normalization, fired only by the lift | Not found in the searches done |

Papers were read as abstracts, and SPECTRA was also keyword-searched. Musec, SPECTRA and 2612.10927 need a full read before any claim goes in a paper.

## 5. Where it matters, and where it does not

- **Clipping at the usual gradient norm prevents most stalls.** If every matrix carries an equal share of the global norm, a 32-layer model with four matrices per layer lets a single matrix spike by at most about 11×, below c* = 24 at r = 4096.
- **It matters when a spike hides under the global clip:** a matrix with a small share of the global norm, such as a rarely used expert or a small layer. With a 1% share, a 100× spike passes.
- **Resetting the momentum is a strong cheap rival.** Muon's step size does not depend on the size of its momentum, so a reset costs it little. The benchmark has that arm.

## 6. Predictions and kill rule

| # | Prediction | Wrong if |
|---|---|---|
| P1 | The number of stalled steps in B0 follows ln(z/z*) / ln(1/β) | off by more than 25% at two of three spike sizes |
| P2 | Using fewer Newton–Schulz steps at r = 192 moves the threshold as 3.4445^s / √r (s = 3: z* ≈ 3) | the threshold does not move |
| P3 | `deflate` recovers part of the B0 loss gap, and the exact-SVD arm behaves the same way | no gap closes, or only one of the two helps |
| P4 | On clean training the fix never fires, so the run is bit-identical | it fires on healthy steps |

P2 is the useful trick: cutting solver steps lets a small model stand in for a much wider one.

**Kill it if** P1 fails, if P4 fails, or if a plain momentum reset matches `cut` at every spike size. In the last case the stall law can still be reported, but the method is not worth a name.

## 7. Known weak points

- **Spike rank.** With k = 1, a spike spread over two or more directions is missed; a test records this. The first measurement should be the rank of real spike gradients.
- **Small effect.** A stall costs healthy training steps, not wrong steps. Our Adam pilot found no lasting damage at realistic spike sizes, and the same may hold here.
- **Solver coefficients.** 485 belongs to the published coefficients and five steps. Other variants have their own number.
