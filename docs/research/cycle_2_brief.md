# Research cycle 2 brief: planned spikes

From Jasraj, 18 Dec 2026, rewritten by Teacher. Owner: Research. Exploratory: it changes nothing in prereg-v3, and approves no code or GPU run.

## The question
Today we treat a loss spike as damage to repair. Jasraj's idea is to stop only fighting spikes and also use them: trigger a spike on purpose, at a chosen moment, size and place, so that training gains something.
**Can a planned spike help training more than the same compute spent normally, and can our undo tools keep the gain while removing the harm?**

## Why this project may have an edge (a hypothesis to attack, not a finding)
A spike changes three things: the weights w, and Adam's m and v. We can already plant a spike of a chosen size and undo m, v or both afterwards. So we could keep the kick to w and remove the poisoned state: "take the kick, undo the poison". Work on helpful spikes may not have separated these. Check that first.

## Start from what we have
R19 in `master-research/output/10_wave2_radical.md`; E9 and T14 in `10_wave2_scale_theory.md`; E25 in `docs/EXPERIMENT_CATALOG.md`; `docs/novelty/gap_ledger.md`; `docs/prereg_v2_results.md` (seed 0: no lasting damage at realistic dose). Extend these, don't repeat them.

## Angles to cover
1. **Kick:** catapult, edge of stability, escaping sharp regions, warm restarts and cyclic learning rates, SAM, noise injection.
2. **Reset and plasticity:** shrink-and-perturb, dormant neurons, warm-start problems, optimizer-state resets.
3. **Placement:** which data, layer, coordinates or moment to put a spike on (rare tokens, hard examples, after a data shift).
4. **State writing:** raising v on purpose as a per-coordinate learning-rate control; what m carries.
5. **Vaccination:** small planned spikes that make later real spikes less harmful.
6. **Probe:** a small known kick as a health test that predicts trouble, in the way engineers use an impulse response.
7. **Other fields:** annealing, control theory (dither, persistent excitation), hormesis, vaccination, controlled burns, chaos engineering, stochastic resonance. Only analogies that give a testable prediction count.
8. **Methodology:** new measurements, controls or ablations that would strengthen the paper even if planned spikes don't help.

## Method, cheap first
1. **Harvest wide.** Query OpenAlex, arXiv, Semantic Scholar and similar with `curl`, save the raw results to your scratchpad, remove duplicates and filter with `jq`. Aim for thousands of records. Don't print raw results into the chat.
2. **Screen.** Read titles for the filtered few hundred, then abstracts for about 60 to 100.
3. **Read closely.** The 10 to 15 nearest papers, methods and results sections.
4. **Generate.** At least 40 short candidates, one line each, across all eight angles. Keep the rejects.
5. **Kill.** For each of the best 10, search for the paper that already did it, and log the queries.
6. **Rank.** Keep the best 3 and one backup.

Report honest counts for each level: records filtered, titles, abstracts, papers read. Never say "thousands of papers read". Say "not found in this search", never "never done". No invented citations.

## Output: `docs/research/cycle_2_planned_spikes.md`
- Half a page in simple words for Jasraj: is this worth doing, yes or no, and why.
- Nearest prior work: what it did, what is left open.
- The best 3 plus backup. For each: the idea in two sentences, the mechanism, a prediction that could fail, the closest paper and the difference, novelty and feasibility 1 to 5, the strongest objection, and the cheapest test (arms, controls, seeds, stop rule, GPU-hours as an estimate).
- **Required controls:** the same compute with no spike; a matched learning-rate bump; random noise of equal size; a spike with the wrong placement; and the kick with the state kept, against the kick with the state undone.
- Methodology additions that fit the 22 January ICML paper, kept apart from later work.
- The rejected list, one line each, with the reason.

## Limits
- No code, commits or runs, and no Python on the Mac. No helper agents.
- Save findings to the file after every step, so a usage limit loses nothing.
- **Usage:** check `get_usage` between steps. At 90% of the 5-hour window, save, post where you stopped, and end your turn.
- Stop after step 3 and report to Teacher. Steps 4 to 6 run after that on a stronger model.
- Stop and report early if a paper already does "keep the kick, undo the optimizer state", or if the evidence says planned spikes can't help.
