# Selected: refocusing, or the spike that comes back

19 Dec 2026. Derived by hand. **Nothing has been run.** "Not found" means not found in the searches done.

## Claim

After a loss spike, the summed response of the model fades in a few steps. That fading is mostly cancellation between
modes that still ring. One small learning-rate pulse at step p brings the response back at step **2p + 1**, on ordinary
data. The height of this return is a direct measure of the damage still stored in (w, m), which the loss cannot show.

If it holds, "the loss has recovered" and "the spike is gone" are different statements, and there is a cheap test that
tells them apart.

## Derivation

Assume v barely changes over the window (a small kick, frozen preconditioner). In the coordinates where the
preconditioned Hessian is diagonal, one mode has sharpness e = η·ψ. Let y be the difference between a kicked run and its
twin, and c = (1−β1)e. Adam without its bias correction gives

    y_{t+1} = (1 + β1 − c) y_t − β1 y_{t−1}                                                           (1)

Its roots are √β1·exp(±iω) with cos ω = (1 + β1 − c)/(2√β1). A mode rings when e lies between (1−√β1)/(1+√β1) ≈ 0.026 and
(1+√β1)/(1−√β1) ≈ 38 at β1 = 0.9. Outside that range it only relaxes, and there is no phase to refocus.

**Free decay.** A kick u to the gradient of step 0 gives y_1 = −(1−β1)u and

    y_t = y_1 · β1^((t−1)/2) · sin(ωt)/sin ω                                                          (2)

We read the state along the kick, Σ_k u_k y_k. In the model this is g·w, the linear change of the kicked batch's own
loss. The sum over modes dies as soon as the phases ωt spread over a full turn. Each mode dies far more slowly, at √β1
per step (time constant about 19 steps at β1 = 0.9).

**The pulse.** In step p only, use the learning rate η(1+ε). The extra displacement is s = ε(y_{p+1} − y_p), and it then
evolves by (1):

    d_{p+1+k} = s · β1^(k/2) · [cos ωk + B sin ωk],   B = (cos ω − √β1)/sin ω                         (3)

s oscillates in ωp and the bracket in ωk. Their product has a part in ω(p+k), which spreads further, and a part in
ω(p−k). The second part has the same phase for **every** mode when k = p. So all modes add up again at t = 2p + 1.

**Height.** The refocused part is ε·c/(2√β1 sin ω) of the free amplitude: 0.06ε at e = 0.1, 0.17ε at e = 1 and 0.60ε at
e = 10. The total decay up to the echo is β1^p.

**The stronger pulse.** Flipping the sign of m before step p reverses every velocity. The refocused share is then
√(1 + q²/4) with q = 2B, about 1.06 at ω = 0.8, against |q|/2 = 0.35 for the part that spreads. The summed signal is odd
around 2p, so it is zero at 2p and largest two or three steps to either side.

## Predictions that can fail

| # | Prediction | Value at β1 = 0.9 |
|---|---|---|
| P1 | The return comes at 2p + 1 for every p, and moves by 2 steps when p moves by 1 | index 2p in the code's series |
| P2 | Its height falls as β1^p | 0.53, 0.35, 0.23 at p = 6, 10, 14 |
| P3 | Its height is linear in ε and in the kick, for small values | |
| P4 | No kick or no pulse gives exactly zero, bit for bit | 0 |
| P5 | β1 = 0 gives no return: without momentum nothing rings | largest right after the pulse |
| P6 | With the flip, the share of the displacement along P·g rises above one half near 2p and is under 0.2 without it | |

P1 with P4 and P5 is the fingerprint. Ordinary slow recovery or noise has no reason to peak at twice the pulse time.

## From diagnosis to repair: refocus, then cut

1. Flip the sign of m, but only for the difference caused by the spike if a twin exists, else on the spiked rows.
2. Wait until the coherence along P·g peaks, about p − 2 steps later.
3. Subtract that one direction from w. One number is fitted, not one per coordinate.

This is not RML: RML subtracts logged gradients from m and v and leaves w alone. Here the dynamics gather the damage, and
one subtraction removes it from w. It is also the weakest part. Flipping all of m costs real progress (about 10 steps of
movement in reverse), so it has to beat that cost.

## Pseudocode

```
snapshot S; check the noop gate: max|Δ| == 0
g  = gradient of the kicked batch at S
for arm in clean, kick, pulse, both:            # same batches in all four
    fork from S
    step 0:  if arm has kick:   g ← (1 + s) g
    step p:  if arm has pulse:  lr ← (1 + ε) lr   (or m ← −m)
    record a_arm[t] = g · (w_t − w_0)  and the loss
echo = (a_both − a_pulse) − (a_kick − a_clean)
report argmax |echo| after p, for p = 6, 10, 14
```

## What would kill it

- **Too little ringing.** If nearly all of the spike's energy sits in modes with e < 0.026, there is nothing to refocus.
  Edge-of-stability work says some modes sit near the top of the range, but not how much spike energy they carry.
- **Batch noise.** The Hessian changes every step, which adds random phase. That is the honest T2 and it may be short.
- **Chaos.** The four arms must stay close. The kick and the pulse are small for that reason.
- **No use.** If the return is real but tiny, this is a measuring tool and not a repair.

**Kill rule.** Dead on the proxy model if, for p = 6, 10 and 14, the peak of |echo| after the pulse is not at 2p ± 2 (code
index) in at least two of the three.

**Cost.** Four forks of about 45 steps per value of p and pulse type, so 24 short forks on the proxy for the full plan.
