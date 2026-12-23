# Four mechanisms from nearby fields, mapped to (w, m, v)

Scores are 1–10 and are judgements, not measurements. Novelty is capped by what the searches found.

| # | Mechanism | Market relevance | Novelty | Implementability | Verdict |
|---|---|---|---|---|---|
| **D** | Muon's hidden denominator | 9 | 6 | 9 | **Selected** |
| C | Token-level accounts of the moments | 8 | 5 | 5 | Runner-up |
| B | Draft, check, roll back for optimizer steps | 6 | 3 | 8 | Killed: already ours |
| A | Null-space edit of the state | 7 | 4 | 6 | Killed: cannot work as stated |

## A. Null-space edit (from model editing: ROME, MEMIT, AlphaEdit)

- **Idea:** change w, m or v only in directions that leave the model's clean outputs unchanged.
- **Map:** w gets the edit; the clean activations define the space to protect.
- **Why it dies:** if the edit leaves clean outputs unchanged, the clean loss is unchanged too, so it cannot recover any loss the spike caused. Protecting *pre-spike* outputs instead is rollback by another name.

## B. Draft, check, roll back (from speculative decoding and KV-cache rollback)

- **Idea:** treat each optimizer step as a draft, verify it a few steps later, and drop only the bad tail.
- **Map:** keep the last few changes to m and v; delete the rejected one.
- **Why it dies:** this is the project's own probation idea (RML-2, `docs/novelty/method.md`). Nothing new would be claimed.

## C. Token-level accounts (from RL collapse work)

- **Idea:** 2602.15620 blames about 0.01% of tokens for RL collapse. Keep a running account of how much of m and v came from the few highest-loss tokens, and remove that share when it turns out to be bad.
- **Map:** m and v are split by source token; w is untouched.
- **Weak point:** needs extra backward passes or per-token gradients, and overlaps a project idea on per-source moment accounting (W5 in `master-research/output`). Worth returning to for RL runs.

## D. Muon's hidden denominator (from the Newton–Schulz solver itself)

- **Idea:** Muon has no v, but it divides its momentum by the Frobenius norm. One large direction inflates that norm, and the fixed number of solver steps cannot lift the other directions back up. The healthy part of the update stalls. That is the same failure as Adam's inflated v, in an optimizer that was thought not to have one.
- **Map:** m is the Muon buffer; the Frobenius norm plays the part of v; w moves only along the spike while the stall lasts.
- **Fix:** take the dominant direction out before normalizing, then put it back at normal size or drop it.
- **Why it wins:** it gives an exact threshold and a stall length that can be proved wrong cheaply, it targets the optimizer the market is moving to, and it runs on the existing harness unchanged.
- **Why novelty is 6, not 9:** spectral clipping for Muon exists (Musec, SPECTRA). The stall, its threshold and its size scaling were not found in the searches done; the general idea of taming large singular values was.
