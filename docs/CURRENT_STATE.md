# Current state of record

Last updated: 2026-12-23 06:50 UTC, by the Research session. Jasraj syncs from this file. Update it in the same
commit as any state change. `docs/VERIFY.md` lists the commands that check each line.

## main

HEAD `45fcf54` (merge of PR #83, natural-spike audit). This file's own merge moves HEAD; check with
`git log --oneline -1 origin/main`.

## Open pull requests

| PR | Title | State | Head |
|---|---|---|---|
| #85 | Paper figures and tables from committed results (zero GPU) | open, CI running (seed-7 fix, legend fix) | `862384f` |
| #84 | natural_spike: OPEN-1B DCP checkpoint loader (CPU test, no run) | open, CI green | `141b519` |
| #59 | Paper draft v0: intro, related work, method, setup | open; bib fixed; waits for reviewer #2 pass; do not merge | `75e19f5` |
| #58 | C3 repair operator: selective reset / restore / clamp / undo | open | `60fcb8f` |
| #23 | Add figures starter (dummy data) with Gate B figure | draft (superseded by #85) | `b7a256f` |
| #22 | Update contributors list with additional details | open | `c61d4cb` |
| #9 to #13 | Dependabot: torch, wandb, pyyaml, huggingface-hub, numpy | open, from 2026-08-19 | — |

The Dependabot PRs all edit `research/requirements.txt`. `preflight.check_env` asserts those exact pins and
prereg-v3 was tagged with them, so none is safe to merge.

## Waiting on Jasraj

1. The box (Avneh). Jasraj handles it; no agent requests it.
2. Dependabot #9 to #13: close all five (recommended) or keep open.
3. #58 (C3 operator, coordinate-level localization goes to the appendix): merge, keep open, or close.
4. #22 and #23: close or keep. #23 is superseded by #85.
5. Section numbering in #59: the draft has 3 Method and 4 Setup; the outline calls Theory 3 and Results 4. The
   placeholders were added after Setup and not renumbered.
6. Credit status (unknown to the agents).

## Waiting on Research or Teacher

1. Reviewer #2 pass on #59 (Teacher assigns it). #59 is not merged before it.
2. #85: after CI passes, download the `paper-figures` artifact and commit the PDFs and .tex files to
   `docs/paper/figures/` and `docs/paper/tables/` on the same branch.

## GPU and box

- MI300X hours: 20 in total, about 13.3 used (5.1 by 10 Nov, about 8.2 on 19 to 20 Dec), about 6.7 left
  [estimate]. Jasraj's cap for the next block: 1.2 GPU-h.
- Box: none. Access ended 2026-12-20 about 07:13 UTC. Not requested.
- Kaggle: resumed (2026-12-20); each run needs Jasraj's go-ahead. Kaggle (CUDA) results are never pooled with
  MI300X results.
- Credits: unknown.

## Deadlines (counted from 2026-12-23)

- ICML abstract, 2027-01-14: 22 days.
- ICML paper, 2027-01-22: 30 days.

## Scope notes (Jasraj, 2026-12-23)

- Natural spikes: OPEN-1B first (#84 is the loader); PolyPythias deferred.
- 124M Runner B: skipped for ICML, noted as a NeurIPS extension.
- Paper prose is Jasraj's; agents build figures, tables and placeholders only.

## Next 3 priorities

1. #85 green, then commit the generated figures and tables (Research).
2. Reviewer #2 pass on #59, then Jasraj decides its merge.
3. Jasraj writes Sections 3 (Theory, Props 1 to 5 as framed in `docs/theory_results.md`) and 4 (Results) from the
   figures and tables.
