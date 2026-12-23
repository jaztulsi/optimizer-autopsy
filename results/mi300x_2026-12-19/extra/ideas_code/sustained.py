"""Spec 2, sustained mild contamination (docs/research/cycle_1_specs.md), at beta2 = 0.999.

    python -m research.autopsy.sustained --config results/mi300x_2026-10-27/t1_pilot/config.yaml --data-dir $DATA \
        --prereg $PREREG --stage pilot --out results/sustained       # seed 1: B*, then masked and B0 per width
    ... --stage repair --width W --seeds 2,3,4 [--no-paired]           # W = the pilot's "passing_width"

B0 replaces a quarter of the rows of W batches from step 1000 by repeated n-grams (junk seed = trunk seed); `masked`
drops those same rows from the loss. Damage = held-out loss(arm) - held-out loss(masked), read at h = W + k.
Readings of the spec: B* is run once per seed, not per width; Pl_0 is replaced by a bit-for-bit check of B* against
the prereg-v3 beta2 = 0.999 instance of the same seed (seed 4 has none, so it is unchecked and labelled so).
"""

import argparse
import json
import math
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from research.analysis.eval import heldout_steps, horizon_probe  # noqa: E402
from research.autopsy import from_prereg  # noqa: E402
from research.autopsy.paired_shrink import shrink  # noqa: E402
from research.baselines import reset  # noqa: E402
from research.data.prepare import get_batch  # noqa: E402
from research.harness.fork import compose, prime_trunk, run_fork  # noqa: E402
from research.harness.trunk import _grad_norm  # noqa: E402
from research.spikes.induce import induce  # noqa: E402

BETAS, INJECT, WIDTHS, KS, FRAC, GATE = (0.9, 0.999), 1000, (1, 20, 100), (1, 20, 100, 200, 500, 900), 0.25, 0.01


def masked_batch(cfg, data_dir, step, block, device):
    """The step's real batch with the rows B0 replaces dropped from the loss (targets -1)."""
    x, y = get_batch("train", step, cfg["train"]["batch_size"], block, data_dir, device)
    y = y.clone()
    y[: math.ceil(FRAC * cfg["train"]["batch_size"])] = -1
    return x, y


def masked_pre_step(data_dir, window):
    def pre_step(step, ctx):
        if step in window:
            dev = next(ctx["model"].parameters()).device
            ctx["batch"] = masked_batch(ctx["cfg"], data_dir, step, ctx["model"].cfg.block_size, dev)

    return pre_step


def masked_grads(model, cfg, data_dir, step) -> dict:
    """The undo target: the masked batch's gradient at the current w, clipped like the trunk; p.grad is restored."""
    params = list(model.named_parameters())
    saved = [p.grad for _, p in params]
    for _, p in params:
        p.grad = None
    x, y = masked_batch(cfg, data_dir, step, model.cfg.block_size, next(model.parameters()).device)
    model(x, y)[1].backward()
    _grad_norm([p for _, p in params], cfg["optim"].get("grad_clip", 0.0))
    out = {n: p.grad.detach().clone() for n, p in params}
    for (_, p), g in zip(params, saved):
        p.grad = g
    return out


def running_sum(sums: dict, window, betas, clean_fn):
    """`pre_opt_step` keeping one decayed sum per tensor instead of a per-step log:
    D <- b * D + (1 - b) * delta at every window step (fp64)."""
    b1, b2 = betas

    def hook(step, ctx):
        if step not in window:
            return None
        if step == window[0]:
            sums.clear()
        clean = clean_fn(step, ctx)
        for n, p in ctx["model"].named_parameters():
            if p.grad is None:
                continue
            g, c = p.grad.detach().double(), clean[n].double()
            m, v = sums.get(n, (0.0, 0.0))
            sums[n] = (b1 * m + (1 - b1) * (g - c), b2 * v + (1 - b2) * (g * g - c * c))
        return None

    return hook


def repair(sums, at, last, kind, stats):
    """`pre_step` at the top of step `at`: kind "mv" or "v" subtracts what is left of the sums (v clamped at 0);
    "paired" undoes v and shrinks m with it (Spec 1's edge rules)."""

    def pre_step(step, ctx):
        if step != at:
            return
        opt = ctx["opt"]
        b1, b2 = opt.param_groups[0]["betas"]
        fell, total = 0, 0
        with torch.no_grad():
            for n, p in ctx["model"].named_parameters():
                if n not in sums:
                    continue
                dm, dv = sums[n]
                m, v = opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"]
                new_v = (v.double() - b2 ** (at - 1 - last) * dv).clamp_min(0).to(v.dtype)
                if kind == "mv":
                    m.copy_((m.double() - b1 ** (at - 1 - last) * dm).to(m.dtype))
                elif kind == "paired":
                    m.copy_(shrink(m, v, new_v)[0])
                fell, total = fell + int((new_v < v).sum()), total + v.numel()
                v.copy_(new_v)
        stats["v_fell"] = fell / total

    return pre_step


def vbar_probe(at, keep=None, ref=None, out=None):
    """`on_step` at the window's last step: the masked arm keeps v in `keep`; B0 logs quantiles of v / v_ref."""

    def on_step(step, info):
        if step != at - 1:
            return
        v = {n: info["opt"].state[p]["exp_avg_sq"] for n, p in info["model"].named_parameters()}
        if keep is not None:
            keep.update({n: x.clone() for n, x in v.items()})
        else:
            r = torch.cat([(v[n] / ref[n].clamp_min(1e-30)).flatten() for n in v])
            r = r[:: max(1, r.numel() // 1_000_000)].float()
            out["v_over_vbar_q"] = torch.quantile(r, torch.tensor([0.5, 0.9, 0.99], device=r.device)).tolist()

    return on_step


def run_seed(cfg, data_dir, snap, ref, *, device, widths, repairs=(), ks=KS) -> dict:
    """B*, then per width: masked, none (B0) and the `repairs`. "damage" = val(arm) - val(masked) by k."""
    s = snap["step"]
    steps, batch = cfg["train"]["max_steps"] - s, cfg["train"]["batch_size"]
    val = heldout_steps(data_dir, batch, cfg["model"]["block_size"])
    hs = sorted({w + k for w in widths for k in ks if w + k <= steps})

    def fork(horizons, pre_step=None, pre_opt_step=None, probe=None):
        got = {}
        on_step = horizon_probe(data_dir, val, batch, [s + h - 1 for h in horizons], got)
        losses = run_fork(
            cfg, data_dir, snap, steps=steps, device=device, seed=False,
            pre_step=pre_step, pre_opt_step=pre_opt_step, on_step=compose(on_step, probe),
        )  # fmt: skip
        return losses, {h: got[s + h - 1] for h in horizons}

    losses, bstar = fork(hs)
    if ref:
        from_prereg.check_replay(ref, "B*", losses)
    out = {"replay_checked": bool(ref), "B*": {"val": bstar, "losses": losses}, "widths": {}}
    for w in widths:
        window = list(range(s, s + w))
        at, mine = s + w, {w + k: k for k in ks if w + k <= steps}
        spike = induce("repeat_ngram", cfg, s, w, frac=FRAC, data_dir=data_dir, seed=cfg["seed"]).pre_step
        vbar = {}
        losses, masked = fork(list(mine), masked_pre_step(data_dir, set(window)), probe=vbar_probe(at, keep=vbar))
        arms = {"masked": {"val": {mine[h]: x for h, x in masked.items()}, "losses": losses}}
        for name in ("none", *repairs):
            stats, sums, pre, rec = {}, {}, spike, None
            if name == "m_reset":
                pre = compose(spike, reset.as_pre_step(at, ("exp_avg",)))
            elif name != "none":
                kind = {"undo_mv": "mv", "undo_v": "v", "paired": "paired"}[name]
                clean = lambda step, ctx: masked_grads(ctx["model"], ctx["cfg"], data_dir, step)  # noqa: E731
                rec = running_sum(sums, window, cfg["optim"]["betas"], clean)
                pre = compose(spike, repair(sums, at, at - 1, kind, stats))
            probe = vbar_probe(at, ref=vbar, out=stats) if name == "none" else None
            losses, got = fork(list(mine), pre, rec, probe)
            arms[name] = {
                "losses": losses,
                "damage": {mine[h]: x - masked[h] for h, x in got.items()},
                **stats,
            }
        arms["masked_minus_Bstar"] = {mine[h]: masked[h] - bstar[h] for h in mine}
        out["widths"][w] = arms
        print(f"seed {cfg['seed']} W={w}:", {n: a["damage"] for n, a in arms.items() if "damage" in a}, flush=True)
    return out


def passing_width(pilot: dict, k=900):
    """The gate: the smallest W in (20, 100) whose B0 damage at k is >= 0.01 nats, else None."""
    widths = pilot["widths"]
    return next((w for w in (20, 100) if w in widths and widths[w]["none"]["damage"][k] >= GATE), None)


def verdict(seeds: list, w: int, k=900) -> str:
    """The repair-stage rule over the fresh seeds. A nonfinite B* excludes a seed; a diverged repair removes nothing."""
    cells = [x["widths"][w] for x in seeds if math.isfinite(x["B*"]["val"][w + k])]
    if len(cells) < 2:
        return "inconclusive: fewer than two seeds"
    none = [c["none"]["damage"][k] for c in cells]

    def removed(c, name):
        d0 = c["none"]["damage"][k]
        d = c.get(name, {}).get("damage", {}).get(k, math.nan)
        return (d0 - d) / d0 if d0 > 0 and math.isfinite(d) else 0.0

    if sum(none) / len(none) < GATE or sum(removed(c, "undo_mv") for c in cells) / len(cells) < 0.1:
        return "falsified"
    ok = all(c["none"]["damage"][k] >= GATE for c in cells) and any(
        all(removed(c, name) >= 0.5 for c in cells) for name in ("undo_mv", "paired")
    )
    return "pass" if ok else "inconclusive"


def main(argv=None):
    from research.configs import load_config

    ap = argparse.ArgumentParser(description="Spec 2, sustained mild contamination")
    for flag in ("--config", "--data-dir", "--prereg"):
        ap.add_argument(flag, required=True)
    ap.add_argument("--stage", choices=("pilot", "repair"), required=True)
    ap.add_argument("--width", type=int, help="repair stage: the pilot's passing width")
    ap.add_argument("--seeds", default="", help="default: 1 for the pilot, 2,3,4 for the repair stage")
    ap.add_argument("--no-paired", action="store_true", help="if Spec 1 was falsified")
    ap.add_argument("--out", default="results/sustained")
    a = ap.parse_args(argv)
    if a.stage == "repair" and not a.width:
        ap.error("--stage repair needs --width")
    from_prereg.preflight()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [int(x) for x in a.seeds.split(",") if x] or ([1] if a.stage == "pilot" else [2, 3, 4])
    widths = WIDTHS if a.stage == "pilot" else (a.width,)
    names = [] if a.stage == "pilot" else ["undo_mv", "undo_v", "paired", "m_reset"]
    if a.no_paired:
        names = [n for n in names if n != "paired"]
    os.makedirs(a.out, exist_ok=True)
    res, path = {"stage": a.stage, "seeds": {}}, os.path.join(a.out, f"{a.stage}.json")
    for i, seed in enumerate(seeds):
        cfg = load_config(a.config)
        cfg["seed"], cfg["optim"]["betas"] = seed, list(BETAS)
        inst = os.path.join(a.prereg, f"s{seed}_b2_0.999_inj{INJECT}")
        ref = from_prereg.load_ref(inst)[0] if os.path.isdir(inst) else None
        snap = prime_trunk(cfg, a.data_dir, INJECT, device=device, deterministic=i == 0)
        res["seeds"][seed] = run_seed(cfg, a.data_dir, snap, ref, device=device, widths=widths, repairs=names)
        if a.stage == "pilot":
            res["passing_width"] = passing_width(res["seeds"][seed])
        else:
            res["verdict"] = verdict(list(res["seeds"].values()), a.width)
        with open(path, "w") as f:
            json.dump(res, f)
    print({k: v for k, v in res.items() if k != "seeds"})


if __name__ == "__main__":
    main()
