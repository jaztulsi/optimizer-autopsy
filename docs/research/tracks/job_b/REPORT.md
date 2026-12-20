# Job B report: refocusing

19 Dec 2026. Branch `research/radical-novelty-v1`, nothing committed.

## Result

The selected idea is **refocusing**: a spike that looks healed comes back at step 2p + 1 after a small learning-rate pulse
at step p. Six hypotheses were written, three were killed, one was dropped, and one (jet lag) is a cheap runner-up.

## Status of each part

| Part | State |
|---|---|
| Literature audit, banned list | Written. New papers read as abstracts or titles only |
| Derivation | Done by hand, in `ideation/selected_hypothesis.md` |
| `src/refocus.py` | Written. `ruff` passes. **Not run** |
| `tests/test_refocus.py` | Written. `ruff` passes. **Not run** |
| Noop gate `max\|Δ\| == 0` | Called before the arms in the test and the driver. **Not run** |
| LLM or GPU result | **None** |

No Python runs on this Mac under the project's rules, so there are no numbers to report. Core harness files are unchanged.

## Baselines and ablations in the code

| Arm | Purpose |
|---|---|
| kick − clean | What anyone sees today: the fading signal |
| pulse − clean | The pulse alone, subtracted out |
| ε = 0 and kick = 0 | Must be exactly zero |
| one mode, and β1 = 0 | Must show no return (model only) |
| momentum flip | The stronger pulse |

Not built: a comparison against RML, SPAM or ZClip. Those repair damage, and the claim here is about seeing it. They
belong in a second step, only if the return is found.

## How to run it

```bash
python -m pytest radical_novelty_v1/tests -q
```

CI does not pick this folder up: it runs only `research/tests/`, on pull requests to main.

## The instructions were cut off

The pasted brief for this job ends in the middle of Phase 6. Anything asked after that point is not covered here.
