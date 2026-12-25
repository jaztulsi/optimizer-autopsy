"""v_bar: the pre-spike running average of Adam's v that the poison score compares v_t against (context-ai §4.7).

`VBarAccumulator` is an `on_step` hook for `train_forward`; the scoring itself is in `score.py`.
"""

from __future__ import annotations

from collections import deque


def compose_on_step(*hooks):
    """Chain several `on_step(step, info)` hooks into one, run in the order given (`train_forward` takes one).

    They share one `info` dict, so a hook that mutates it affects the hooks after it.
    """
    hooks = [h for h in hooks if h is not None]

    def on_step(step, info):
        for h in hooks:
            h(step, info)

    return on_step


class VBarAccumulator:
    """Debiased, lagged EMA of Adam's `v` by parameter name, as an `on_step` hook: v_bar <- rho v_bar + (1-rho) v_t.

    Use: `on_step=compose_on_step(detector, vbar)`; the detector calls `vbar.freeze()` when it fires; then `read()`.
    """

    # Memory: one float32 copy of v per lag slot plus one (~44 MB each at the proxy, ~0.5 GB at 124M).

    def __init__(
        self,
        *,
        rho=0.99,
        warmup=0,
        every=1,
        lag=1,
        store_device="cpu",
        store_dtype=None,
        pause_if=None,
    ):
        if not 0.0 < rho < 1.0:
            raise ValueError(f"rho must be in (0, 1), got {rho}")
        if lag < 0:
            raise ValueError("lag must be >= 0")
        self.rho = float(rho)
        self.warmup = int(warmup)
        self.every = int(every)
        self.lag = int(lag)
        self.store_device = store_device
        self.store_dtype = store_dtype
        self.pause_if = pause_if

        self._ema: dict | None = None
        self._pending: deque = deque()
        self.n = 0  # folded updates -- the exponent in the debias term
        self.first_step: int | None = None
        self.last_step: int | None = None
        self.frozen = False
        self.skipped = 0

    # -- the hook -----------------------------------------------------------------------

    def __call__(self, step, info):
        """The `on_step(step, info)` hook; reads `info["opt"]` and `info["model"]`."""
        if self.frozen:
            return
        if step < self.warmup or (step - self.warmup) % self.every:
            return
        if self.pause_if is not None and self.pause_if(step, info):
            self.skipped += 1
            return

        snap = self._read_v(info["model"], info["opt"])
        if snap is None:  # no AdamW state yet (step 0 before the first opt.step())
            return
        # The lag: on_step fires after opt.step(), so when the detector sees a spike at step t, v_t already holds
        # the spiking gradient. Holding each v back `lag` steps lets freeze() leave an EMA of steps <= t - lag only.
        self._pending.append((step, snap))
        while len(self._pending) > self.lag:
            self._fold(*self._pending.popleft())

    def _read_v(self, model, opt):
        import torch

        name_by_id = {id(p): n for n, p in model.named_parameters()}
        out = {}
        for group in opt.param_groups:
            for p in group["params"]:
                name = name_by_id.get(id(p))
                if name is None:
                    raise RuntimeError("optimizer param not in model.named_parameters()")
                st = opt.state.get(p, {})
                if "exp_avg_sq" not in st:
                    return None
                dt = self.store_dtype or torch.float32
                out[name] = st["exp_avg_sq"].detach().to(self.store_device, dt).clone()
        return out

    def _fold(self, step, snap):
        if self._ema is None:
            self._ema = {k: t.clone().zero_() for k, t in snap.items()}
            self.first_step = step
        elif self._ema.keys() != snap.keys():
            raise RuntimeError("parameter names changed mid-run")
        for k, t in snap.items():
            self._ema[k].mul_(self.rho).add_(t, alpha=1.0 - self.rho)
        self.n += 1
        self.last_step = step

    # -- control ------------------------------------------------------------------------

    def freeze(self):
        """Stop accumulating; call it from the spike detector. The `lag` slots in flight are dropped (contaminated)."""
        self.frozen = True
        self._pending.clear()
        return self

    def flush(self):
        """Fold the lagged slots in anyway, for a clean run that ended without a spike."""
        while self._pending:
            self._fold(*self._pending.popleft())
        return self

    # -- read ---------------------------------------------------------------------------

    def read(self, *, debias=True) -> dict:
        """{param_name: tensor}, the debiased EMA; keys match a `harness.snapshot`'s `v`."""
        if self._ema is None or self.n == 0:
            raise RuntimeError("v_bar is empty: no steps were folded in (check warmup/lag/freeze)")
        if not debias:
            return {k: t.clone() for k, t in self._ema.items()}
        # Not cosmetic: a zero-started EMA is far too low for ~1/(1-rho) folds, which shrinks the denominator of
        # p_i = |u.(v - v_bar)| / |u.v_bar| and makes every direction look poisoned (the null would share the bias).
        c = 1.0 - self.rho**self.n
        return {k: (t / c) for k, t in self._ema.items()}

    def read_flat(self, index, *, debias=True):
        """`read()` as one flat torch vector in `curvature.param_index` order."""
        import torch

        vb = self.read(debias=debias)
        parts = []
        for name, p in index:
            if name not in vb:
                raise RuntimeError(f"v_bar has no entry for {name!r}")
            parts.append(vb[name].to(p.device, torch.float32).reshape(-1))
        return torch.cat(parts)

    @property
    def effective_window(self) -> float:
        """~1/(1-rho), in folded updates (times `every` for trunk steps): how large `n` must be to mean anything."""
        return 1.0 / (1.0 - self.rho)

    def status(self) -> dict:
        return {
            "n": self.n,
            "rho": self.rho,
            "effective_window": self.effective_window,
            "debias": 1.0 - self.rho**self.n if self.n else 0.0,
            "first_step": self.first_step,
            "last_step": self.last_step,
            "pending": len(self._pending),
            "frozen": self.frozen,
            "skipped": self.skipped,
            "warmed_up": self.n >= self.effective_window,
        }

    # -- persistence --------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "ema": self._ema,
            "n": self.n,
            "rho": self.rho,
            "first_step": self.first_step,
            "last_step": self.last_step,
            "frozen": self.frozen,
        }

    def load_state_dict(self, sd) -> None:
        self._ema = sd["ema"]
        self.n = sd["n"]
        self.rho = sd["rho"]
        self.first_step = sd.get("first_step")
        self.last_step = sd.get("last_step")
        self.frozen = sd.get("frozen", False)
        self._pending.clear()


# --------------------------------------------------------------------------------------
# Self-check -- GPU/Kaggle only (CLAUDE.md §1). Not run on the workstation.
# --------------------------------------------------------------------------------------


def _selfcheck_vbar() -> dict:
    """Checks, on a toy model with real AdamW: debiasing is exact on a constant v, `lag=1` + `freeze()` drops the
    flagged step, and `state_dict` round-trips."""
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    lin = nn.Linear(4, 3, bias=False)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8)

    def step_once(scale=1.0):
        opt.zero_grad(set_to_none=True)
        x = torch.ones(2, 4) * scale
        lin(x).pow(2).sum().backward()
        opt.step()
        return {"loss": 0.0, "grad_norm": 0.0, "lr": 1e-3, "model": lin, "opt": opt}

    # 1. constant v -> debiased EMA == v after one fold, and after many.
    vbar = VBarAccumulator(rho=0.99, lag=0)
    info = step_once()
    const = {n: torch.full_like(p, 7.0) for n, p in lin.named_parameters()}
    for p in lin.parameters():
        opt.state[p]["exp_avg_sq"] = torch.full_like(p, 7.0)
    for s in range(5):
        vbar(s, info)
    got = vbar.read()
    for n in const:
        err = (got[n] - const[n]).abs().max().item()
        assert err < 1e-5, f"debiased EMA of a constant is off by {err:.3e} (debias broken?)"
    assert abs(vbar.read(debias=False)[next(iter(const))].max().item() - 7.0) > 0.1, (
        "undebiased EMA should still be visibly low after 5 folds -- the test is not testing debias"
    )

    # 2. lag=1 + freeze excludes the flagged step.
    vbar2 = VBarAccumulator(rho=0.9, lag=1)
    for s in range(4):
        info = step_once()
        for p in lin.parameters():
            opt.state[p]["exp_avg_sq"] = torch.full_like(p, float(s + 1))
        vbar2(s, info)
    assert vbar2.last_step == 2, f"lag=1 folded up to step {vbar2.last_step}, expected 2"
    vbar2.freeze()
    assert vbar2.last_step == 2, "freeze() must discard the in-flight (contaminated) slot"
    assert vbar2.n == 3, f"expected 3 folds, got {vbar2.n}"

    # 3. round-trip.
    sd = vbar2.state_dict()
    fresh = VBarAccumulator(rho=0.9, lag=1)
    fresh.load_state_dict(sd)
    a, b = vbar2.read(), fresh.read()
    for n in a:
        assert torch.equal(a[n], b[n]), f"state_dict round-trip changed {n}"

    print(f"v_bar selfcheck OK: {vbar.status()}")
    return {
        "claim": "debiased EMA is exact on a constant v; lag=1 + freeze() excludes the flagged "
        "step; state_dict round-trips",
        "debias_max_abs_err": float(max((got[n] - const[n]).abs().max().item() for n in const)),
        "undebiased_value_after_5_folds": float(vbar.read(debias=False)[next(iter(const))].max().item()),
        "undebiased_expected": 7.0,
        "lag_last_folded_step": int(vbar2.last_step),
        "lag_last_folded_step_expected": 2,
        "lag_n_folds": int(vbar2.n),
        "state_dict_round_trip": True,
        "passed": True,
    }


if __name__ == "__main__":
    _selfcheck_vbar()
