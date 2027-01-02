# Current state of record

Last updated: 2027-01-02 07:21 UTC, by the OPEN-1B host coding session. Jasraj syncs from this file. Update it in the same
commit as any state change. `docs/VERIFY.md` lists the commands that check each line.

## main

HEAD is the merge of PR #89 (Avyank's localizer cleanup: scoring moved from `localizer/poison.py` to `localizer/score.py`;
`localize_run.py` gains `--manifest`, `--resume`, per-run failure tolerance and the 19 Dec reseeding fix; CPU tests
only, not run on a GPU). Before it: #88 merged as `5903f2b`, #87 (OPEN-1B run script; CPU tests only, not run), #58 merged as `5d2d4f0`
(C3 operator, kept as an appendix negative result; it ran at c = 1 only and is not rerun), #85 as `8df3f5a`,
#84 as `247c067`, #86 as `15de5f0`. Check with `git log --oneline -1 origin/main`.

## Open pull requests

| PR | Title | State | Head |
|---|---|---|---|
| #93 | OPEN-1B host for open1b_run: model, exact batches, optimizer order | open; CI pending; CPU tests only, not run on a GPU; waiting on Jasraj to merge | `54d5d67` |
| #59 | Paper draft v0 | open; renumbered (`1980042`); reviewer #2 pass 1 added; M1 fixed (`93d971b`); do not merge | `93d971b` |
| #22 | Update contributors list (Eknoor, 2026-11-11) | open, stale; kept for Jasraj (see below) | `c61d4cb` |

#59 is now 3 Setup, 4 Theory, 5 Experiments, 6 Discussion; the pass is `docs/paper/reviewer2_pass1.md`. #22: main's
contributors list was rewritten since, but #22 names Solomon, Alexander Xu and Ishaan, who are not on main.

Closed on 2026-12-23 by Jasraj's decision: Dependabot #9 to #13 (pins are reproducibility-critical; reopen only if
a pin breaks) and #23 (superseded by #85).

## Waiting on Jasraj

1. The box (Avneh) and AMD credit. Jasraj handles both; no agent requests the box.
2. #22: update (rebase onto the new list) or close.
3. Reviewer #2 pass 1 on #59: five major points (hardware claim, fixed in `93d971b`; setup and statistics
   cover prereg-v3 only, stale §5.3 status, intro omits Props 3 and 5 and Paired Shrink, P4b's margin) and
   eleven minor ones. The other prose fixes are Jasraj's.
4. #93 (OPEN-1B host): merge or not. It is not bitwise the run's own code (the kernels are in the closed `repop`
   package); the batch hash check and the audit need the box; the audit as written is far over the 1.2 GPU-h cap.

## Waiting on Research or Teacher

1. Nothing assigned. #59 is not merged until the prose for Sections 4 and 5 is in and the reviewer #2 issues are
   addressed (Jasraj, 2026-12-23). No other section of the draft is touched until Jasraj and the Teacher draft it.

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
- MI300X Paired Shrink row: seed 7 excluded (one spike step before the box ended); the caption is right (Jasraj).
- Section numbering in #59: 3 Setup, 4 Theory (Props 1 to 5), 5 Experiments, 6 Discussion (Jasraj).

## Next 3 priorities

1. Jasraj writes Sections 4 (Theory, Props 1 to 5 as framed in `docs/theory_results.md`) and 5 (Experiments) from
   the figures and tables, and answers reviewer #2 pass 1.
2. If a box lands: the OPEN-1B audit (`research/gpu/open1b_run.py`, merged in #87; it needs a host module: model class,
   the run's batches, tokens per step; all [UNV]). GPU-hours unknown until a step is timed.
3. Reviewer #2 pass 2 on #59 after the prose.
