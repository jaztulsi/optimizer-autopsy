# Verify the state of record

Each command checks one line of `docs/CURRENT_STATE.md`. Run them from the repo root; they need git, gh and jq only.

```bash
git fetch && git log --oneline -1 origin/main
```
Proves which commit main's HEAD is.

```bash
gh pr list --state open --json number,title,headRefOid,isDraft
```
Proves which PRs are open, their head commit and whether each is a draft.

```bash
gh pr checks 85
```
Proves whether a PR's CI (lint, secret-scan, test) passed; put any PR number in place of 85.

```bash
gh pr view 83 --json state,mergeCommit
```
Proves a PR is merged and gives its merge commit; put any PR number in place of 83.

```bash
git worktree list
```
Proves which local worktrees exist and which branch and commit each holds.

```bash
jq '."A2_inj1000 | Px30 | h1000"' results/kaggle_11m_2026-12-21/kaggle_11m_results/summary.json
```
Reproduces the CUDA headline: no-repair damage 0.0209 nats (7 seeds) for the c = 30 spike at step 1000.

```bash
grep -n "0.19278" docs/prereg_v3_results.md
```
Shows the MI300X undo-v damage at c = 30 (0.19278 nats, 7 seeds) in the committed prereg-v3 results.

```bash
grep -n -A12 "Paper framing" docs/theory_results.md
```
Shows the allowed claim for each of Props 1 to 5.
