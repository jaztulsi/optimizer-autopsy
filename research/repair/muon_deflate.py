"""Muon with a deflated Newton-Schulz step, as hooks on the existing AdamW harness.

Muon divides its momentum M by ||M||_F and then runs a few Newton-Schulz steps, each of which grows a small
singular value by at most COEF[0]. One huge direction inflates ||M||_F, so every healthy direction enters too
small to reach 1 and stalls (docs/research/tracks/job_c/SELECTED_APPROACH.md). The fix takes the top-k space out first.

The harness is untouched: Muon's buffer lives in AdamW's `exp_avg` slot (an EMA with beta1, and Muon ignores
the buffer's scale), so snapshots, SPAM, resets and the RML undo all act on it as they are. Only the hidden
2-D matrices get the Muon update; embeddings and LayerNorms keep AdamW's.
"""

from __future__ import annotations

import torch

COEF = (3.4445, -4.7750, 2.0315)  # Muon's published quintic
STEPS = 5


def newton_schulz(M, steps: int = STEPS):
    """Muon's approximate polar factor of M."""
    if M.size(0) > M.size(1):
        return newton_schulz(M.mT, steps).mT
    a, b, c = COEF
    X = M / (M.norm() + 1e-30)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X


def split_top(M, k: int = 1, iters: int = 3):
    """(U, T, R): orthonormal U spanning M's top-k left space, T = U^T M, remainder R = M - U T.

    Subspace iteration from M's k largest rows: no random draw, so a replay stays bitwise. Three rounds are
    enough where the result is used, because the fix only fires when the top-k space dominates M."""
    V = M[M.norm(dim=1).topk(min(k, *M.shape)).indices].mT
    for _ in range(iters):
        U = torch.linalg.qr(M @ V).Q
        V = M.mT @ U
    return U, V.mT, M - U @ V.mT


def _lift(M, R, steps):
    """How far Newton-Schulz can lift the typical direction of R when M sets the norm; below 1 = stalled."""
    return float(COEF[0] ** steps * R.norm() / (M.norm() * min(M.shape) ** 0.5))


def bulk_lift(M, k: int = 1, steps: int = STEPS) -> float:
    """The stall meter: >= 1 the healthy directions can reach full size, < 1 they move at about that fraction."""
    return _lift(M, split_top(M, k)[2], steps)


def muon_direction(M, mode: str = "muon", k: int = 1, steps: int = STEPS):
    """(direction, momentum to keep). Modes:
    muon     plain Newton-Schulz;
    svd      exact polar factor (ablation: no finite-step limit, so no stall);
    deflate  if the bulk is stalled, orthogonalize it alone and add the top-k space back at size 1;
    cut      if the bulk is stalled, orthogonalize it alone and drop the top-k space from the momentum too.
    When the bulk is not stalled, deflate and cut return exactly what muon returns."""
    if mode == "muon":
        return newton_schulz(M, steps), M
    if mode == "svd":
        P, _, Qh = torch.linalg.svd(M, full_matrices=False)
        return P @ Qh, M
    if mode not in ("deflate", "cut"):
        raise ValueError(f"unknown mode {mode!r}")
    U, T, R = split_top(M, k)
    if not _lift(M, R, steps) < 1:  # also the way out for a zero or NaN momentum
        return newton_schulz(M, steps), M
    bulk = newton_schulz(R, steps)
    if mode == "cut":
        return bulk, R
    P, _, Qh = torch.linalg.svd(T, full_matrices=False)
    return bulk + U @ (P @ Qh), M


def is_hidden(name: str, p) -> bool:
    return p.ndim == 2 and ".h." in name


def muon_step(base, mode: str, k: int, ns_steps: int, step: int, ctx: dict):
    """A `pre_opt_step(step, ctx)` once the first four arguments are bound with functools.partial.

    Runs `base` (a baseline's own hook, or None) first. AdamW then steps as usual and updates `exp_avg`; the
    returned callable replaces its update of the hidden matrices by Muon's, scaled by sqrt(max(m, n)) so its
    entries have Adam-like size (the scaling of 2502.16982, without its 0.2)."""
    after_base = base(step, ctx) if base else None
    model, opt = ctx["model"], ctx["opt"]
    if ctx.get("skip_update"):
        return after_base
    group = {p: g for g in opt.param_groups for p in g["params"]}
    hidden = [p for n, p in model.named_parameters() if is_hidden(n, p) and p.grad is not None]
    before = [p.detach().clone() for p in hidden]

    def after():
        with torch.no_grad():
            for p, w in zip(hidden, before):
                g, m = group[p], opt.state[p]["exp_avg"]
                d, keep = muon_direction(m, mode, k, ns_steps)
                if keep is not m:
                    m.copy_(keep)
                p.copy_(w * (1 - g["lr"] * g["weight_decay"]) - g["lr"] * max(m.shape) ** 0.5 * d)
        if after_base is not None:
            after_base()  # last, so a one-step LR change (SPAM's warmup) applies to Muon too

    return after


def plant(name: str, at: int, c: float, rank: int = 1, seed: int = 0):
    """A `grad_hook` adding a rank-`rank` spike of c times the matrix's own gradient norm at step `at`.
    Uses its own generator, so the run's RNG stream does not move."""

    def hook(step, micro, model):
        if step != at or micro:
            return
        p = dict(model.named_parameters())[name]
        gen = torch.Generator().manual_seed(seed)
        U, V = (torch.linalg.qr(torch.randn(n, rank, generator=gen)).Q for n in p.shape)
        p.grad.add_((U @ V.mT).to(p.grad) * (c * p.grad.norm() / rank**0.5))

    return hook
