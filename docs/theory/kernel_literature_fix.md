# Prop 1 kernel: is there a published per-coordinate → aggregate correction? (22 Dec 2026)

**Verdict: no.** None of the papers checked gives a correction that turns a per-coordinate Adam law into an aggregate
loss prediction and can be tested with only what prereg-v3 logged: x̄ and the q10 / q50 / q90 of the per-coordinate
dose. Every cross-coordinate term found needs per-coordinate pairs, the Hessian, or adjoint weights. The logs do not
hold any of these.

## What the logs hold, and what an aggregate law would need

The kernel predicts, per coordinate, the protection share π(x_i), where x_i = (1−β2)z_i² is the dose. The held-out loss
change is a weighted sum. Under a diagonal quadratic loss, coordinate i enters with weight w_i ∝ h_i x_i, where h_i is
its curvature. So π_agg = Σ ω_i π(x_i) with ω_i = w_i D_i ≥ 0 (`kernel_novel_methods.md` §0). The logs give only the
marginal quantiles of x, not h, and not how h and x co-vary. A published correction is testable here only if it needs
nothing more than that marginal.

## Papers checked

| Paper | What it has | Cross-coordinate term? | Testable with (x̄, q10, q50, q90)? |
|---|---|---|---|
| Gao et al., arXiv 2612.11735v2 | Same-source bound m_i² ≤ C v_i, with C = (1−β1)² / ((1−β2)(1−q)) and q = β1²/β2 (weighted Cauchy–Schwarz over the history). Cross-time C_{s,r} (App. C.1, Eq. 16). Loss: ΔL ≈ ∇Lᵀz (Prop 2) and g_hᵀδθ + ½δθᵀℋδθ (App. C.3, Eq. 26). Overlap factor P⋆ = nΣm̂²Δ² / ((Σm̂²)(ΣΔ²)) (App. C.2, Eqs. 23–24) | The bound is scalar, one coordinate at a time, used as a repair constraint (REBUILD_M), not as a loss predictor. P⋆ is a co-location factor across coordinates | No. P⋆ needs per-coordinate (m̂_i, Δ_i) pairs. The Hessian term needs ℋ |
| Bai et al., arXiv 2506.04805 | v_t ≈ β2 v_{t−1} decoupling (Remark 4.7), heuristic and rigorous only for a 1-D quadratic. Stability criterion λ_max(Ĥ_t) < 2/η; predictor λ_grad = ∇LᵀĤ∇L / ‖∇L‖² | No correlation term. Coupling enters only through the full preconditioned Hessian Ĥ. (The paper states α ≈ √β2 in one place and β2 in another) | No. It needs Ĥ |
| Xu, arXiv 2608.20442 | Transport–valuation: O_T(+1) − O_T(−1) = ∫ Σ_t ⟨λ_t, d_t⟩ dα, a first-order adjoint over the whole state. Signed Shapley shares cancel (90.9% on SmolLM2; 62.7–83.6% on TinyLlama) | No coupling theorem. Cross-coordinate effects sit inside the adjoint λ_t | No. It needs adjoint weights |
| Noisy quadratic model, arXiv 1907.04164 | L = ½ Σ h_i θ_i², diagonal and co-diagonalised. The loss per dimension is weighted by h_i | None, by construction | No. It needs h_i per coordinate |
| Zhang et al., arXiv 2402.16788 | Block-diagonal Hessian assumed | No off-diagonal term | No |
| Molybog et al., arXiv 2304.09871 | Assumes independence across time and coordinates; r = m/√v is bimodal near ±β1/√β2; a descent condition (Eq. 2) | Post-spike time correlation of the gradient is a missing term, not a correction they give | No |
| Kunstner et al., arXiv 1905.12558 | The empirical Fisher is not curvature | Relevant as a warning: v is not a proxy for h | — |
| Xie, Mohamadi & Li, arXiv 2410.08198 | Coordinate-wise smoothness from row sums Σ_j \|∇²_ij L\|. Second-order term ½η² Σ_b H_b ‖g_b‖² / (v_b + ε); ‖H‖_{1,1} as the proxy | Yes, through the row sums | No. It needs the Hessian row sums |

Abstracts only, not verified in full: Podorozhny, arXiv 2608.22145 (a "diagonal mass ρ"); Tang, arXiv 2609.18314; arXiv
2608.16760. None claims an aggregate-from-quantiles result in its abstract. No paper was found that gives an impulse
response for Adam's state, per coordinate or aggregate.

Searches run: "Adam per-coordinate analysis aggregate loss", "gradient correlation Adam", "loss Hessian Adam dynamics",
"second moment inflation aggregate", "diagonal Hessian assumption failure Adam", "moment coupling optimizer state".

## What the literature does settle

1. **The aggregation weight is curvature, and curvature is not v.** The noisy quadratic model and Gao's App. C.3 weight
   each coordinate's loss change by its curvature. Kunstner et al. show that v (an empirical Fisher) is not that
   curvature. So the |u| weight PR #77 used, and the count weight, are modelling choices. Neither follows from the
   kernel.
2. **Every cross-coordinate correction found needs pairs or a Hessian.** Gao's P⋆, Xie et al.'s row sums and Bai et
   al.'s λ_grad all need data joined per coordinate, or Hessian products. Marginal quantiles cannot supply that.
3. **No paper fixes the gap for us.** Any rescue would have to come from the logs (`kernel_fix_hypotheses.md`) or from
   a zero-parameter construction (`kernel_novel_methods.md`).
