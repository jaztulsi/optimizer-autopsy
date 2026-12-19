# Assumptions, abstraction, mechanisms and six hypotheses

19 Dec 2026. Nothing here has been run.

## 1. Five deep assumptions, inverted

| # | Everyone assumes | Inversion |
|---|---|---|
| I1 | When the loss and the state norms are back to normal, the spike is over | It can be hidden by cancellation, and a later event can bring it back |
| I2 | All coordinates live on the same clock, the step counter | A spike makes each coordinate's clock run at its own speed |
| I3 | State that does not change the function does not matter | It stores the spike and returns it later |
| I4 | Damage is spread over coordinates and must be removed coordinate by coordinate | It can be gathered into one known direction first |
| I5 | The cure for a disturbance is to remove it | A second, equal disturbance can undo the spreading |

## 2. The problem with no machine-learning words

A very large crowd of pendulums of different lengths hangs from one bar. Someone hits the bar once. We can only watch the
sum of all positions. After a moment the sum is still, and everyone goes home. Three questions: is the crowd really at
rest? Can we find out without measuring every pendulum? If not at rest, what single action makes all of them return
together, so that one hand can stop them?

## 3. Four distant mechanisms, enriched before use

| Field | Mechanism in its own terms | What it replaces here |
|---|---|---|
| Nuclear magnetic resonance | After a pulse, spins rotate at slightly different speeds and the summed signal dies in time T2*. It is not lost: a second pulse at time p reverses the phases and the signal returns at 2p. The height of the echo, not the first decay, measures the true memory T2. The same happens in plasmas, where it is called a plasma echo and undoes Landau damping. | The representation: (w, m) becomes a set of phases, not two lists |
| Circadian biology | Every cell has its own clock. Jet lag is not damage to cells. It is cells that disagree about the time, and it heals when a common signal resets them. | The time axis: each coordinate gets its own time |
| Gauge theory | Some changes of variables leave every observable the same. They are still real: they set how later forces act. | The state space: split into visible and invisible parts |
| Genetics | Two genes that sit close together are inherited together. Breaking the link needs a recombination event, and its rate measures the distance. | The causal unit: a linked block instead of a coordinate |

## 4. Six hypotheses

### H0. Refocusing: the spike that comes back
A spike kicks all modes of (w, m) at once. Their sum fades within a few steps because they ring at different frequencies,
so the spike looks healed. A single harmless learning-rate pulse p steps later makes them line up again, and the spike's
effect returns at step 2p + 1, when nothing happens in the data. Its height shows how much of the spike is still stored.
A momentum sign flip is a stronger pulse, and at the refocusing time the damage lies mostly along one known direction, so
one subtraction removes it.

### H1. Jet lag: a spike puts coordinates in different time zones
An inflated v slows a coordinate. Its lost time is Σ_t (1 − 1/√(1 + xβ2^t)) steps. The hypothesis: most of w's difference
to the clean twin is lag, not error. *Test:* for each group find the shift s that minimizes ‖w_spiked(t) − w_clean(s)‖ and
see how much of the distance is left.

### H2. Dark memory
The spike changes the norm of weights that a normalization layer makes irrelevant to the output. The change is invisible,
but it sets the effective learning rate, and it decays only through weight decay, over about 1/(ηλ) steps. *Test:* rescale
only those norms to the clean twin's values and see if the future changes.

### H3. Linked blocks
The spike's mark on m is low rank and its mark on v is the elementwise square of the same thing, so rows and columns are
inherited together. *Test:* a repair of a whole block beats the same budget spent on the worst coordinates.

### H4. Conservation of poison
No rule that reads only (m, v) and keeps the good memory can remove the bad, because the two are mixed by the same
weights. *Test:* an impossibility proof plus the error floor it predicts.

### H5. Yoked control
In psychology, a yoked control receives the same events without the link between action and event. Give a clean run the
spiked run's exact step sizes but its own gradients. What damage is left is due to direction, not pace.

## 5. Rejection gate and scores

Gate: reject if (a) the project could have thought of it unaided, (b) it is only surprising and not useful, or (c) it is a
variation of something known. Then the disguise check against SPAM, SWIFT, RML, Sophia, Shampoo, Muon and PLAN_V8 §5.
Scores out of 10: surprise (S), mechanism (M), falsifiable (F), use (U).

| Hypothesis | Gate | Disguise check, nearest work | S | M | F | U | Verdict |
|---|---|---|---|---|---|---|---|
| **H0 Refocusing** | Pass | None found. The pulse repairs nothing by itself, it reveals | 9 | 9 | 10 | 5 | **Selected** |
| H1 Jet lag | Pass | Layer-wise connectivity; 2602.22158 and 2611.12832 | 7 | 8 | 9 | 6 | Runner-up. It needs no new training, only saved snapshots |
| H2 Dark memory | Weak on (c) | 2610.18085 is close | 6 | 8 | 8 | 4 | Drop |
| H3 Linked blocks | Fails (c) | Rank-limited repair in PLAN_V8, Kronecker repair R10 | 4 | 7 | 8 | 5 | Kill |
| H4 Conservation | Fails (b) | Turns into a proof about a narrow class of rules | 5 | 6 | 5 | 3 | Kill |
| H5 Yoked control | Fails (c) | 2612.11735 separates pace from direction in a similar way | 4 | 7 | 8 | 5 | Kill as a claim, keep as a control |
