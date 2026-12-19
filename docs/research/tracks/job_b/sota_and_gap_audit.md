# State of the art and gap audit

19 Dec 2026. Sources: `master-research/output/02`–`13`, `references.bib` (43 entries), PLAN_V8 §5, and new arXiv and web
searches. Papers found in the new searches were read as abstracts or titles only. "Gap" means not found in those
searches, not proven empty.

## What the earlier audit already settled

| Files | What they settle | What that closes |
|---|---|---|
| `02_*` (lineage, catalogue, adjacent fields, skeptic, verification) | Where loss-spike work comes from, 19 transfers from other fields, and which early claims failed a source check | Clipping, resets, rollback and localization are all crowded |
| `03_novelty_matrix` | The open cell is post-spike, sign-aware, causally validated repair. v2 says it is narrower than first thought | Claiming "first repair" |
| `04`, `05` | 63 scored ideas. Primary: where damage lives in (w, m, v), and how to undo it | Those 63 ideas |
| `06`–`08` | Formal problem, pre-registration, code blueprint | |
| `09_analysis` | How long Adam remembers: m about 10 steps, v about 1/(1−β2) | Memory half-life as a claim |
| `10_wave2_*` | 35 more ideas, scale theory, estimation and security angles. The scale file already writes each mode as a second-order recurrence | Those 35 ideas, and the recurrence itself |
| `11`–`13` | Reviewer attacks and fact checks. Anti-windup ceiling, damage mediation and fault injection have near neighbours | K1–K7, K9 and K10 as firsts |

## The 2025–2026 frontier, by what it does to the state

| Line | Examples | What it assumes |
|---|---|---|
| Why spikes happen | Bai et al. 2506.04805, 2604.16809 (delayed spikes), 2610.38277 (quantization), 2605.06152 (slingshots) | The cause is the target |
| Stop the step | ZClip, AdaGC 2502.11034, SPAM 2501.06842 | The spike is an input problem |
| Protection by v | Biswas (OPT 2026), 2602.10204 (Patitucci & Mokhtari) | v sets what a spike can do |
| Replay and causality | 2304.01373, 2608.19762, 2609.17380, 2612.11735 | Compare two endpoints |
| Undo | SWIFT 2302.06173, our RML family | A log exists |
| Dynamics of momentum | 2602.00334 (adaptive momentum), 2505.13196 (VRAdam), 2608.20638 (oscillation at the edge of stability), Central Flows 2410.24206 | Oscillation is noise or a stability question |

## The gap

Every line above reads the state **at rest**: one number per coordinate, at one time, after one event. Nobody in this
list treats the joint (w, m) motion as something with a **phase**, which can look gone and still be there. That matters
here, because our own v2 run found "no lasting damage" by reading loss, which is a sum over many modes. A sum can be zero
while its parts are not.

Searches for spin echo, Hahn echo, plasma echo, Landau damping, refocusing and dephasing together with optimizers, SGD,
momentum or training returned nothing that applies them to a training run. The repo's own "echo" checks
(`autopsy/echo.py`) are a different thing: the m-tail after a spike. To avoid confusion this folder says *refocusing*.

Crowded areas to stay out of: non-commuting order of updates (2603.25047, 2606.24993, 2608.15976) and thermodynamic
irreversibility (2605.21933, 2607.27281).
