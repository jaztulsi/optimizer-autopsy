# Phase 2: banned assumptions

19 Dec 2026. Every claim in `02_candidate_claims.md` has to break at least one assumption below.

## The seven assumptions

Almost every paper on loss spikes or optimizer state shares these, and so does our own RML. "RML" means the repair
family in this repo: RML-1 (subtract a logged spike), RML-2 (probation), RML-3 (Appeal, not built).

| # | Assumption | Who relies on it | What breaks if it is false |
|---|---|---|---|
| A1 | **Averages forget timing.** An EMA is a blurred sum, so knowing when a shock hit needs a log, a detector or an old snapshot. | Clipping, ZClip, AdaGC, SPAM, SWIFT; RML-1 (needs `log`), RML-2 (needs a quarantine buffer), our localizer (needs v̄) | One checkpoint could be read like a dated rock sample, with nothing recorded in advance. |
| A2 | **A healed loss means a healed model.** | Every spike paper that reports "steps to recover"; our survival readout | Damage could be present and invisible, and come back later. |
| A3 | **Bigger spikes do more harm at every moment after the spike.** | Clipping thresholds, dose sweeps, every ratio detector (g²/v, \|m\|/√v) | There would be a moment when the size of the spike does not matter. |
| A4 | **Repair means editing a tensor** (w, m or v). | Resets, rollback, SWIFT, RML-1 and RML-2 | Repair could be done by choosing what the optimizer sees next. |
| A5 | **One decay rate per moment is enough to describe its memory.** | Adam, Lion, Muon, Sophia, and every repair built for them | Memory content could be separated by age, and one age removed. |
| A6 | **Forgetting destroys the shock.** "Wait it out" and "lower beta" both assume the mass goes away. | β2 tuning, AdEMAMix, adaptive β2, warm restarts | A linear memory would only delay payment, so no decay setting could ever repair anything. |
| A7 | **The future response depends only on the current loss level.** Two runs at the same loss are treated as the same run. | Fork comparisons at a fixed horizon, checkpoint selection, "survival" metrics | A hidden record of past spikes would change how the next spike lands. |

## Banned solution types

Taken from the request. A candidate is dropped if it is one of these under a new name.

1. Tuning a clipping threshold, warmup, beta1, beta2 or the learning rate.
2. Using a heuristic threshold to decide when to trigger RML or a rollback.
3. Chaining two standard methods ("use X, then run Y").

Also dropped: anything already listed in PLAN_V8 §5 or Appendix A (stall law, info half-life, GLR undo, ringdown
meter, triage, Kronecker repair and the rest), because it would not be new to this project.

## How each assumption was found

Each one answers "what would a reviewer not even think to ask about?" for the methods in
`master-research/output/02`–`13`. A1, A4 and A6 come from listing what every repair needs as input. A2, A3 and A7 come
from listing what every evaluation reads as output. A5 comes from the state format itself.
