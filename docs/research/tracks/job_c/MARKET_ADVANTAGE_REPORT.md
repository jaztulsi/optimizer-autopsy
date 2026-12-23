# Market advantage report, 19 December 2026

**Result so far:** one selected mechanism with a formula that can be proved wrong cheaply, a prototype, nine tests and a 13-arm benchmark. **Nothing has been run.** There are no measured results in this report. Only lint and format checks have passed.

## 1. What the market scan says

- The field is moving from Adam to Muon-type optimizers, and loss spikes are being reported there too.
- Published Muon fixes shrink large singular values (Musec, SPECTRA, TrasMuon). In the searches done, none asks what one spike does to the healthy directions, or for how long.
- Fixes are judged by whole-run loss. Matched replays of a single spike, which this project has, were not found for Muon.

Sources and how much of each was read: `../intel/MARKET_AND_YOUTUBE_RADAR.md`. No YouTube recording could be confirmed: `../youtube_arxiv_notes/TALKS.md`.

## 2. Winning design: Muon's hidden denominator

Muon has no v, but it divides its momentum by the Frobenius norm. One spike inflates that norm, and the fixed number of Newton–Schulz steps cannot lift the healthy directions back to full size. They stall.

| Prediction | Formula | Example (β = 0.95) |
|---|---|---|
| Spike size in momentum that causes a stall | z* = 485 / √r | 35 at r = 192; 7.6 at r = 4096 |
| Same, in gradient units | z* / √(1−β²) | 112 at r = 192; 24 at r = 4096 |
| Stall length | ln(z/z*) / ln(1/β) | 37 steps for z = 100, r = 1024 |

**Fix:** take the dominant direction out before normalizing, orthogonalize the rest, then put it back at normal size (`deflate`) or drop it (`cut`). It acts only when the healthy part is provably stalled, so there is no threshold to tune.

Scores: market relevance 9, novelty 6, implementability 9. Novelty is 6 because spectral clipping for Muon already exists. The stall law is the stronger claim; the fix is the weaker one.

## 3. Verification status

| Check | Status |
|---|---|
| `ruff check` and `ruff format` | passed |
| Nine CPU tests, `tests/test_muon_deflate.py` | **not run**: this project does not run code on the workstation, and CI only collects `research/tests/` |
| Benchmark, `tests/benchmark.py` | **not run**: needs a GPU session approved by Jasraj |
| Guardrail files `determinism.py`, `preflight.py` | untouched; no file outside this folder and `.claude/skills/` changed |

### Benchmark arms

| Arm | Question |
|---|---|
| B*, B*_again | Are two clean replays identical? If not, the run stops |
| B0 | What does the spike cost with no defence? |
| ZClip, SPAM | Do current defences already solve it? |
| m_reset | Is a plain momentum reset just as good? **The strongest rival** |
| v_reset | Control: Muon matrices do not use v |
| RML_undo_m | How good is an exact undo that needs a log? |
| deflate, cut | The method |
| svd, B*_svd | Ablation: no finite-step limit, so no stall |
| B*_deflate | Does the fix stay out of healthy training? |

### To run it, once approved

```bash
python -m market_crosspollinate_v1.tests.benchmark --cfg research/experiments/proxy/config.yaml --data DIR --inject 1000 --steps 300 --c 30 300 3000 --ns-steps 5 3 --out out.json
```

This trains two trunks of 1,000 steps and 78 forks of 300 steps. Time it on one spike size first. `--c 30` is below the predicted threshold at five solver steps and above it at three, which tests the size law on a small model.

## 4. Decision rule

- **Keep** if the stall length matches the formula within 25% for at least two of three spike sizes, the fix never fires on clean training, and `cut` beats `m_reset` at some spike size.
- **Report the law only** if the stall is real but `m_reset` does as well.
- **Drop** if the stall length misses, or the fix fires on healthy steps.

One seed is a pilot, not a claim. A paper claim needs the project's usual seeds and a preregistered rule.

## 5. How to stay first

1. **Own the instrument.** Others compare final loss. Keep leading with bit-identical replays of one spike, because that shows cause.
2. **Publish the law before the fix.** A formula with a threshold is hard to scoop by a slightly better clipper, and anyone can check it.
3. **Measure the rank of real spike gradients first.** The method assumes it is low. No paper measuring it was found, so the measurement is useful even if the method fails.
4. **Position SpikeState as a benchmark.** Release matched sets per spike: state before, state after, the clean counterfactual, and the loss of each repair. Add a Muon split, which no current plan has. State plainly that its novelty is rated low-confidence in `PLAN_V8.md` §5 and recheck for rival datasets before announcing.
5. **Watch the closest rivals.** Read Musec (2609.11655), SPECTRA (2603.14315) and 2612.10927 in full now, and search arXiv weekly for "Muon" with "spike", "outlier" or "singular value".
6. **Keep claims narrow.** Write "not found in the searches done" until the full reads are finished.

## 6. Risks

- Ordinary gradient clipping prevents most stalls. The case that matters is a spike in a matrix holding a small share of the global norm, such as a rarely used expert.
- A stall loses training time but does not push weights the wrong way, so lasting damage may be small.
- With k = 1, the method misses a spike spread over several directions.
- The formulas assume a flat healthy spectrum. Real spectra are not flat, so the onset will be gradual.
