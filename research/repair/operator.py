"""Repair operator (C3): edit Adam's moments on the localized groups only, leave the rest of the state alone.

Input is PLAN_V8 §6.4's `Localization` (from `localizer.poison.localize`): each selected group names a
tensor, optional rows [start, stop) along dim 0, and a channel ("m", "v" or "m+v"). Rows of the same
tensor that several groups select are united first, so every coordinate is edited once (an overlap must
not undo twice). `loc=None` means every tensor, all rows: the global baselines (Bvreset, Bvbar, band clamp)
through the same code, so selective vs global differ only in the mask.

Modes (PLAN_V8 §6.5):
  reset    m and/or v -> 0 on the rows (selective Bg / Bvreset).
  restore  v -> v**(1-alpha) * T**alpha, T = `ref` (v_bar or fresh g^2). alpha=1 is selective Bvbar; the
           stability-certified alpha (largest with lambda_grad <= (1-delta) 2/eta) is the caller's to pick.
  clamp    v -> clip(v, a*T, b*T), band = (a, b). The required baseline: if it matches the localized
           repair, the localizer adds nothing.
  undo     selective RML-1: subtract the logged window's surviving contribution (autopsy/undo.py's math)
           from m and/or v on the rows only, v clamped >= 0.

w and Adam's step counter are never touched. Slots: `as_pre_step(loc, mode, at_step)` is the pre-spike
route (fork from the snapshot at inject_step, replay the spike, repair after the window; the RML
precedent, CLAUDE.md §7.2); `as_intervention` fires once at fork start (post-spike snapshot); `repair`
edits a snapshot dict and returns a copy.
"""

from __future__ import annotations

from research.autopsy.undo import CHANNELS as _UNDO_CHANNELS
from research.localizer.poison import rows_slice, validate_localization

MODES = ("reset", "restore", "clamp", "undo")
CHANNELS = {**_UNDO_CHANNELS, "m+v": _UNDO_CHANNELS["mv"]}
_LOG_INDEX = {"exp_avg": 0, "exp_avg_sq": 1}  # undo log entries are (dm, dv)


def _masks(states: dict, loc, channels: str) -> dict:
    """{(name, key): bool mask over dim 0} -- the union of every selected group's rows."""
    import torch

    if loc is None:
        if channels == "auto":
            raise ValueError("loc=None (global) needs explicit channels, not 'auto'")
        return {
            (n, k): torch.ones(st[k].shape[0] if st[k].dim() else 1, dtype=torch.bool)
            for n, st in states.items()
            for k in CHANNELS[channels]
        }
    validate_localization(loc)
    masks = {}
    for gid in loc["selected"]:
        g = loc["groups"][gid]
        name = g["tensor"]
        if name not in states:
            raise KeyError(f"group {gid!r}: no optimizer state for tensor {name!r}")
        ch = g["channel"] if channels == "auto" else channels
        rows = g["rows"] if isinstance(g["rows"], slice) else rows_slice(g["rows"])
        for k in CHANNELS[ch]:
            t = states[name][k]
            m = masks.setdefault((name, k), torch.zeros(t.shape[0] if t.dim() else 1, dtype=torch.bool))
            m[slice(None) if rows is None else rows] = True
    return masks


def _alive(log: dict, name: str, at_step: int, beta: float, i: int):
    """The logged window's surviving contribution to one moment at the top of `at_step` (fp64), as in undo.undo."""
    out = None
    for s, entry in log.items():
        if name in entry:
            out = (1 - beta) * beta ** (at_step - 1 - s) * entry[name][i] + (0 if out is None else out)
    return out


def _edit(states, loc, mode, *, channels, ref, alpha, band, log, at_step, betas) -> int:
    """Apply `mode` in place to `states` = {name: {"exp_avg": m, "exp_avg_sq": v}}. Returns coordinates edited."""
    import torch

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "undo":
        if not log:
            raise RuntimeError("undo: empty log -- did the record hook run over the spike window?")
        if at_step is None or max(log) >= at_step:
            raise ValueError(f"undo needs at_step after the logged window (log ends at {max(log)}, at_step={at_step})")
    masks = _masks(states, loc, channels)
    edited = 0
    with torch.no_grad():
        for (name, k), rows in masks.items():
            t = states[name][k]
            x = t.double()
            if mode in ("restore", "clamp"):
                if k != "exp_avg_sq":
                    raise ValueError(f"{mode} has a v reference only; {name!r} asks for m")
                if ref is None or name not in ref:
                    raise KeyError(f"{mode}: ref has no entry for {name!r}")
                T = torch.as_tensor(ref[name]).to(x.device).double()  # v_bar is kept on CPU, v may be on the GPU
                if tuple(T.shape) != tuple(t.shape):
                    raise ValueError(f"ref[{name!r}] shape {tuple(T.shape)} != v shape {tuple(t.shape)}")
            if mode == "reset":
                new = torch.zeros_like(x)
            elif mode == "restore":
                new = x.clamp_min(0).pow(1 - alpha) * T.clamp_min(0).pow(alpha)
            elif mode == "clamp":
                new = torch.minimum(torch.maximum(x, band[0] * T), band[1] * T)
            else:
                d = _alive(log, name, at_step, betas[_LOG_INDEX[k]], _LOG_INDEX[k])
                if d is None:
                    continue
                new = x - d
                if k == "exp_avg_sq":
                    new = new.clamp_min(0)
            rows = rows.to(t.device)  # masks are built on CPU, the moments may be on the GPU
            mask = rows.view(-1, *[1] * (t.dim() - 1)) if t.dim() else rows.view(())
            t.copy_(torch.where(mask, new.to(t.dtype), t))
            edited += int(mask.expand_as(t).sum())
    return edited


def _opt_states(model, opt) -> dict:
    """{name: opt.state[p]} for params with moments; named_parameters() lists tied weights once (under wte)."""
    return {n: opt.state[p] for n, p in model.named_parameters() if "exp_avg" in opt.state.get(p, {})}


def apply(model, opt, loc, mode, *, channels="auto", ref=None, alpha=1.0, band=(0.5, 2.0), log=None, at_step=None):
    """Edit `opt`'s moments in place on `loc`'s selected groups (or everything if `loc` is None).
    `channels="auto"` takes each group's own channel. Returns how many coordinates were edited."""
    return _edit(
        _opt_states(model, opt),
        loc,
        mode,
        channels=channels,
        ref=ref,
        alpha=alpha,
        band=band,
        log=log,
        at_step=at_step,
        betas=opt.param_groups[0]["betas"],
    )


def repair(
    snapshot, loc, mode, *, channels="auto", ref=None, alpha=1.0, band=(0.5, 2.0), log=None, at_step=None, betas=None
) -> dict:
    """A copy of `snapshot` (harness/snapshot.py's dict) with m/v edited as `apply` would. `w` is shared,
    not copied (never edited). `undo` needs `betas` and `at_step`."""
    if mode == "undo" and betas is None:
        raise ValueError("repair(mode='undo') needs betas=(b1, b2)")
    out = {**snapshot, "m": {n: t.clone() for n, t in snapshot["m"].items()}}
    out["v"] = {n: t.clone() for n, t in snapshot["v"].items()}
    states = {n: {"exp_avg": out["m"][n], "exp_avg_sq": out["v"][n]} for n in out["m"]}
    _edit(
        states, loc, mode, channels=channels, ref=ref, alpha=alpha, band=band, log=log, at_step=at_step, betas=betas
    )
    return out


def as_intervention(loc, mode, **kw):
    """`intervention(model, opt)` for run_fork: repair once at fork start (a post-spike snapshot)."""

    def intervention(model, opt):
        apply(model, opt, loc, mode, **kw)

    return intervention


def as_pre_step(loc, mode, at_step: int, **kw):
    """`pre_step(step, ctx)` repairing once at the top of `at_step` (the pre-spike route; for undo,
    `at_step` is also the undo's own step, as in undo.as_undo_pre_step)."""
    if mode == "undo":
        kw["at_step"] = at_step

    def pre_step(step, ctx):
        if step == at_step:
            apply(ctx["model"], ctx["opt"], loc, mode, **kw)

    return pre_step
