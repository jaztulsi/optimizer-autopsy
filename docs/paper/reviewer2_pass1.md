# Reviewer #2, pass 1: PR #59 at `1980042`

Read on 2026-12-23 against `docs/paper/draft_sections.md` (Sections 1 to 3, placeholders 4 to 6). Each point names the
line, what is wrong, and the source that shows it. No prose is proposed here; Jasraj and the Teacher write it. Line
numbers are those of `draft_sections.md` at `1980042`.

**Verdict:** not ready to merge. Points M1 to M3 are factual contradictions that a reviewer would catch on the first
read.

## Major

**M1. The hardware claim is false for half the results.**
- Line 7 says the draft does not use the Kaggle CUDA results.
- Lines 39 to 40 (contribution 1) say every result comes from one MI300X.
- Line 155 (§3.5) says all runs reported are on one AMD MI300X.
- But these are CUDA (Kaggle T4) only, by their own captions and `docs/theory_results.md` (lines 11, 13, 27, 396):
  - Prop 3: Fig 3, Table 4.
  - Prop 5: Fig 2, Table 2.
  - Table 1a.
  - Table 3: Paired Shrink against the baselines.
- The paper needs a stated two-platform design: which result ran where, and that nothing is pooled.
- Evidence for the CUDA Δ = 0 gate exists for the first Kaggle batch (`docs/research/kaggle_11m_results.md`,
  line 14). Whether the 22 Dec 2³ batch passed its own gate is [UNV] here. Check it before §3.5's "re-checked on
  every changed training loop" covers those runs.

**M2. §3.5 and §3.6 describe only prereg-v3.**
- The setup gives one configuration: 2,000 steps, MI300X, seeds 1 to 7.
- The CUDA batches differ:
  - Table 3, bottom: damage read at step 1199.
  - Table 2: read at s + 300.
  - Table 3, top: A2 at c = 30.
- Each experiment's configuration needs a line, or a pointer to a table of them.
- §3.6 describes only the preregistered sign-flip test. Three other analyses have no stated rule:
  - Table 2's frozen rule (p = 0.031 against 0.05/7, per its caption).
  - The exploratory comparisons in Table 3.
  - The 1b Paired Shrink row.
- Every result in §5 needs a label, confirmatory or exploratory.

**M3. §5.3's status is stale in three places.**
- Lines 46 to 47 (contribution 3) call the selective operator "planned and has not run". It ran at c = 1 on the
  MI300X box of 19 to 20 Dec. It is kept as an appendix negative result (`docs/theory_results.md`, line 470; PR #58,
  merged as `5d2d4f0`). Contribution 3 still lists it as a contribution.
- Line 239 (open items) calls "AUROC 0.43–0.70" the coordinate-level localizer result. That is wrong. The source,
  `docs/SUMMARY.md` line 220, gives AUC 0.43, 0.64 and 0.70 for separating spike *steps* from normal steps. That is
  step-level detection, not coordinate-level localization. The Research session wrote this line in the 23 Dec
  renumber commit; correct it before anything cites it.
- §5.1, line 184: "planted v inflations … check the localizer". This belongs with §5.3 now.

**M4. The intro does not say what §5 will show.**
- The main-finding paragraph (lines 49 to 53) and the contributions cover prereg-v3 only.
- Four results named in §4 and §5.2 are missing: the ceiling (Prop 3), the module 2³ (Prop 5), Paired Shrink and the
  dose kernel (Fig 4).
- "No repair clearly helps" (line 51) holds at c = 1. Table 3 reports a repair at c = 30. A reviewer will ask which
  regime the headline is about.

**M5. "All five primary predictions pass" (line 49) hides the margin.**
- `docs/prereg_v3_results.md` (line 29) marks P4b "Pass, only just": p = 0.0234 against α = 0.025.
- Expect the question; state the margin where the claim is made.

## Minor

1. **Header (lines 3 to 7).** It still says "revised 2026-12-22", and it carries the false Kaggle line (M1).
2. **§5.1 doses (line 182).** It says "c ∈ {10, 30}", but the β2 arms use doses scaled by √(0.05/(1−β2)): 22.4 and
   67.1 at 0.99, 70.7 and 212 at 0.999 (`docs/prereg_v3.md`, lines 36 to 40).
3. **§5.1 remedy battery (lines 186 to 189).** `docs/prereg_v3.md` (line 37) puts "remedy battery at c = 1, lag 3" on
   the β2 = 0.999 row. Say which β2 the remedy battery used.
4. **§3.6, "no seed was excluded" (line 166).** True for prereg-v3. The MI300X Paired Shrink row drops seed 7
   (exploratory; accepted by Jasraj 23 Dec, and its caption says so). One clause would stop a reader seeing a
   contradiction.
5. **§3.2, the σ ruler (lines 111 to 113).** The data-order SD of 0.0047 nats comes from one seed and one step
   (prereg-v2, seed 0, step 1800). Every σ in the paper rests on it; expect "does it hold at step 1000 and on other
   seeds?"
6. **§2, Pythia (lines 83 to 84).** It says Pythia resumes from released checkpoints *and optimizer states*.
   `research/autopsy/natural_spike.py` (docstring (b)) says Pythia and PolyPythias release weights only.
   `references.bib` has a separate entry for one 160M final-step checkpoint with ZeRO states. One of these is wrong
   for the general claim [UNV]; check 2304.01373.
7. **§2, "Natural spikes are not yet studied" (lines 86 to 87).** It does not say whether this is about the field or
   about this paper. §6 promises OPEN-1B external validity. The run script is PR #87 (CPU tests, not run, no box). If
   it does not run before 22 Jan, §6 must say that natural spikes are untested.
8. **Citations.**
   - `aithal2026megatrondet` is an NVIDIA blog post.
   - `anon2026adamwspikes` is marked "Double-blind; re-check before the deadline".
   - `gao2026newer` has no confirmed arXiv ID.
   - `biderman2023pythia` says "ICML 2023 venue unverified".
   - All 18 cited keys exist in `master-research/references.bib`.
9. **§3.5, "The total compute budget is 20 GPU-hours" (line 156).** That is the MI300X budget. The Kaggle T4 hours
   are not counted; state both, or say which.
10. **§1, "undoing both removes nearly all of it" (line 53).** No number is given. `docs/prereg_v3_results.md`
    (line 56) says the same in words; give the number from the table there.
11. **§4, Prop 2.** Prop 2 is "invariance only, one seed", and the ride-along could test it in 0 of 7 seeds
    (`docs/theory_results.md`, lines 26 and 466). Expect a reviewer to ask why an untestable proposition is
    included.

## Checked and correct

Each number below matches its source.

| Claim | Source |
|---|---|
| +0.0004 nats, interval inside ±0.01 | `prereg_v3_results.md`, P1: +0.00044 |
| Largest mean gain 0.0014 nats | `prereg_v3_results.md`, line 112 |
| π(10) − 0.5 = +0.304 | `prereg_v3_results.md`, P3a |
| Median chaos floor SD 2.3×10⁻⁸ nats | `prereg_v3_results.md`, line 117 |
| Data-order SD 0.0047 nats | `prereg_v2_results.md`, line 84 |
| Exclusion rule: 0.3 nats, 2.833; K = 8 placebos | `prereg_v3.md`, lines 25 and 122 |
| Two families at one-sided α = 0.025; smallest p 1/128 with 7 seeds | `prereg_v3.md`, line 62 |
| 3 layers, 6 heads, width 192, context 256 | `experiments/proxy/config.yaml` |
| lr 3×10⁻⁴, weight decay 0.1, clip 1.0, batch 64 | `experiments/proxy/config.yaml` |
| 2,000 steps | `prereg_v3.md`, line 17 (the config file's default is 5,000) |
| About 100M tokens, 0.5% held out | `data/prepare.py`: `target_tokens`, `val_fraction = 0.005` |
| β1 arms at step 1800; β2 horizons of one and ten memories | `prereg_v3.md`, lines 36 to 43 |
| SPAM, ZClip, AdaGC, rollback and detector-timed skip are in the remedy battery | `prereg_v3_results.md`, lines 93 to 103 |

## Not checked in this pass

- The prose of Sections 4 to 6 (placeholders).
- The figures' visual content.
- Whether each §5.2 placeholder's figure or table matches the claim Jasraj will write.
