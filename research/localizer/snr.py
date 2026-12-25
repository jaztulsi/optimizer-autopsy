"""SNR localizer: update SNR |m_hat|/sqrt(v_hat), directional SNR (a t-statistic along each u_i), and groups.

A group is one contiguous slice of the flat parameter vector in `curvature.layout` order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def as_np(x, dtype=np.float64) -> np.ndarray:
    """A torch tensor (any device) or array-like -> a numpy array."""
    if hasattr(x, "detach"):
        x = x.detach().to("cpu").numpy()
    return np.asarray(x, dtype=dtype)


# --------------------------------------------------------------------------------------
# Groups
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Group:
    """One slice [start, stop) of the flat vector: tensor `tensor`, rows (r0, r1) of it or None for all of it."""

    tensor: str
    rows: tuple[int, int] | None
    start: int
    stop: int


def groups_by_tensor(layout) -> dict[str, Group]:
    """One group per tensor. `layout` is `curvature.layout(index)`."""
    return {e["name"]: Group(e["name"], None, e["offset"], e["offset"] + e["numel"]) for e in layout}


def groups_by_head(layout, n_head: int) -> dict[str, Group]:
    """Like `groups_by_tensor`, but each `*.attn.c_attn` weight and bias is split into q/k/v rows per head.

    `attn.c_proj` is NOT split: its per-head slices are columns, which are not contiguous in the flat vector.
    """
    out = {}
    for e in layout:
        name, shape, off = e["name"], tuple(e["shape"]), e["offset"]
        if not name.endswith("attn.c_attn.weight") and not name.endswith("attn.c_attn.bias"):
            out[name] = Group(name, None, off, off + e["numel"])
            continue
        # c_attn is Linear(C, 3C): rows [0, C) are q, [C, 2C) k, [2C, 3C) v; head h owns hd = C/n_head rows of each.
        three_c = shape[0]
        if three_c % 3 or (three_c // 3) % n_head:
            raise ValueError(f"{name}: {three_c} rows do not split into 3 x {n_head} heads")
        c = three_c // 3
        hd = c // n_head
        row = e["numel"] // three_c  # elements per row (C for the weight, 1 for the bias)
        for part, tag in enumerate("qkv"):
            for h in range(n_head):
                r0 = part * c + h * hd
                r1 = r0 + hd
                out[f"{name}[{tag}{h}]"] = Group(name, (r0, r1), off + r0 * row, off + r1 * row)
    return out


def check_groups(groups, dim: int) -> None:
    """Raise unless the groups tile [0, dim) exactly once: no gaps, no overlaps."""
    spans = sorted((g.start, g.stop) for g in groups.values())
    pos = 0
    for a, b in spans:
        if a != pos or b <= a:
            raise ValueError(f"groups do not tile the flat vector: gap or overlap at {pos} (next span {a}..{b})")
        pos = b
    if pos != dim:
        raise ValueError(f"groups cover {pos} of {dim} entries")


def flat_from_named(named: dict, layout) -> np.ndarray:
    """{param_name: tensor} (a snapshot's `m` or `v`, or a v_bar) -> one flat float64 vector in layout order."""
    parts = []
    for e in layout:
        if e["name"] not in named:
            raise KeyError(f"no entry for {e['name']!r}")
        t = as_np(named[e["name"]]).reshape(-1)
        if t.size != e["numel"]:
            raise ValueError(f"{e['name']!r} has {t.size} entries, layout says {e['numel']}")
        parts.append(t)
    return np.concatenate(parts) if parts else np.zeros(0)


# --------------------------------------------------------------------------------------
# 1. Update SNR
# --------------------------------------------------------------------------------------


def snr(m, v, eps=1e-8, *, adam_step=None, betas=None) -> np.ndarray:
    """Elementwise |m_hat| / (sqrt(v_hat) + eps).

    With `adam_step` and `betas`, m and v are bias-corrected as AdamW does; without them, raw m and v are used.
    """
    m, v = as_np(m), as_np(v)
    if np.any(v < 0):
        raise ValueError("v has a negative entry; it is a variance")
    if adam_step is not None and betas is not None:
        b1, b2 = betas
        m = m / (1.0 - b1 ** int(adam_step))
        v = v / (1.0 - b2 ** int(adam_step))
    return np.abs(m) / (np.sqrt(v) + eps)


# --------------------------------------------------------------------------------------
# 2. Directional SNR
# --------------------------------------------------------------------------------------


def directional_snr(proj) -> np.ndarray:
    """|mean| / standard error per column of an (n, k) array of projections g_j . u_i; needs n >= 2.

    Zero variance gives +inf if the mean is nonzero and 0 if it is zero.
    """
    p = as_np(proj)
    if p.ndim != 2:
        raise ValueError(f"expected an (n, k) array, got shape {p.shape}")
    n = p.shape[0]
    if n < 2:
        raise ValueError(f"directional SNR needs >= 2 microbatch gradients, got {n}")
    mean = p.mean(axis=0)
    se = np.sqrt(p.var(axis=0, ddof=1) / n)
    zero_se = np.where(mean != 0, np.inf, 0.0)
    return np.divide(np.abs(mean), se, out=zero_se, where=se > 0)


def project_microbatch_grads(model, batches, U, *, index=None, loss_fn=None) -> np.ndarray:
    """(n, k) array of g_j . u_i: one row per microbatch, one column per row of the (k, dim) block `U`.

    Each gradient is projected and dropped before the next, so memory is one gradient, not n.
    """
    import torch

    from research.localizer.curvature import grad_flat, param_index

    index = param_index(model) if index is None else index
    p0 = index[0][1]
    Ut = U if torch.is_tensor(U) else torch.from_numpy(np.asarray(U))
    Ut = Ut.to(p0.device, p0.dtype)
    rows = []
    for b in batches:
        g = grad_flat(model, b, index=index, loss_fn=loss_fn)
        rows.append((Ut @ g).detach().to("cpu", torch.float64).numpy())
    model.zero_grad(set_to_none=True)
    return np.stack(rows) if rows else np.zeros((0, Ut.shape[0]))
