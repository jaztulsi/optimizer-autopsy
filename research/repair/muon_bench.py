"""Head-to-head on one planted spike under Muon: B0, B*, ZClip, SPAM, resets, RML undo, deflate, cut, exact SVD.

    python -m research.repair.muon_bench --cfg research/experiments/proxy/config.yaml \
        --data DIR --inject 1000 --steps 300 --c 30 300 3000 --ns-steps 5 3 --out out.json

GPU work: needs Jasraj's go-ahead for the session. Every arm runs with the trunk's global clip off, so only the
arm's own defence meets the spike. All arms share one Muon trunk per --ns-steps value.

--out is rewritten after every arm: {stamp, trunks, cells: {"c=..,ns=..": {arm: {losses, lift, gap}}}}. To resume
a killed run, give the same command again; it rebuilds the trunk and skips the finished arms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from functools import partial

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from research.autopsy import undo  # noqa: E402
from research.autopsy.mve import _resume_mismatch, _stamp  # noqa: E402
from research.baselines import reset, spam, zclip  # noqa: E402
from research.harness.fork import run_fork  # noqa: E402
from research.harness.snapshot import capture  # noqa: E402
from research.harness.trunk import build_model_opt, train_forward  # noqa: E402
from research.repair.muon_deflate import bulk_lift, muon_step, plant  # noqa: E402

TARGET = "transformer.h.0.mlp.c_fc.weight"


def arms(data_dir, inj, zstate):
    """{name: (mode, spiked, pre_step, base pre_opt_step)}."""
    log = undo.new_log()
    after = inj + 1
    return {
        "B*": ("muon", False, None, None),
        "B*_again": ("muon", False, None, None),  # the gate: must equal B* exactly
        "B*_deflate": ("deflate", False, None, None),  # does the fix leave healthy training alone?
        "B*_svd": ("svd", False, None, None),  # the svd arm's own clean run
        "B0": ("muon", True, None, None),
        "ZClip": ("muon", True, None, zclip.as_pre_opt_step(zstate)),
        "SPAM": ("muon", True, None, spam.as_pre_opt_step(start=inj)),
        "m_reset": ("muon", True, reset.as_pre_step(after, ("exp_avg",)), None),
        "v_reset": ("muon", True, reset.as_pre_step(after, reset.V_ONLY), None),
        "RML_undo_m": (
            "muon",
            True,
            undo.as_undo_pre_step(log, after, "m"),
            undo.as_record_hook(log, [inj], data_dir=data_dir),
        ),
        "deflate": ("deflate", True, None, None),
        "cut": ("cut", True, None, None),
        "svd": ("svd", True, None, None),
    }


def train_trunk(cfg, data_dir, inj, *, ns_steps=5, device=None):
    """Train Muon to `inj` with the global clip off: (cfg used, snapshot, ZClip state). Seed before calling."""
    cfg = {**cfg, "optim": {**cfg["optim"], "grad_clip": 0.0}}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, opt = build_model_opt(cfg, device)
    z = zclip.ZClip()
    hook = partial(muon_step, None, "muon", 1, ns_steps)
    train_forward(model, opt, cfg, data_dir, 0, inj, device, on_step=z.observer(), pre_opt_step=hook)
    return cfg, capture(model, opt, step=inj), z.state_dict()


def run(trunk, data_dir, inj, steps, c, *, k=1, rank=1, ns_steps=5, device=None, only=None, out=None, save=None):
    """Fork every arm from `trunk`. Returns {arm: {losses, lift, gap}}, where `lift` is the stall meter of the
    spiked matrix and `gap` the summed loss difference to the arm's own clean run. Arms already in `out` are
    skipped, and `save()` is called after each new one."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg, snap, zstate = trunk
    out = {} if out is None else out
    for name, (mode, spiked, pre_step, base) in arms(data_dir, inj, zstate).items():
        # Checked before each arm, so a failed gate costs two arms, not all of them, and stops a resumed run too
        if "B*" in out and "B*_again" in out and out["B*"] != out["B*_again"]:
            raise RuntimeError("two clean forks differ: no gap below can be trusted")
        if name in out or (only and name not in only):
            continue
        lift = []

        def on_step(step, info, lift=lift):
            p = dict(info["model"].named_parameters())[TARGET]
            lift.append(bulk_lift(info["opt"].state[p]["exp_avg"], k, ns_steps))

        losses = run_fork(
            cfg,
            data_dir,
            snap,
            steps=steps,
            device=device,
            on_step=on_step,
            grad_hook=plant(TARGET, inj, c, rank) if spiked else None,
            pre_step=pre_step,
            seed=False,
            pre_opt_step=partial(muon_step, base, mode, k, ns_steps),
        )
        out[name] = r = {"losses": losses, "lift": lift}
        clean = out.get("B*_svd" if name.endswith("svd") else "B*")
        if clean:
            r["gap"] = sum(a - b for a, b in zip(losses, clean["losses"]))
        gap, stalled = r.get("gap", float("nan")), sum(v < 1 for v in lift)
        print(f"c={c:g},ns={ns_steps} {name:>12} gap={gap:+.4f} stalled={stalled}", flush=True)
        if save:
            save()
    return out


def main():
    from research.configs import load_config
    from research.harness.determinism import seed_everything

    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--inject", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--c", type=float, nargs="+", default=[30.0, 300.0, 3000.0])
    ap.add_argument("--ns-steps", type=int, nargs="+", default=[5])
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--arms", nargs="+", help="run only these; the slow exact-SVD arms are B*_svd and svd")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config(a.cfg)
    seed = cfg.get("seed", 1337)
    seed_everything(seed, deterministic=True)
    res = {"stamp": _stamp(cfg), "trunks": {}, "cells": {}}
    if os.path.exists(a.out):
        with open(a.out) as f:
            old = json.load(f)
        if bad := _resume_mismatch(old["stamp"], res["stamp"]):
            raise SystemExit(f"{a.out} differs in {', '.join(bad)}: resume would mix runs; use a new --out")
        res = old

    def save():
        with open(a.out + ".tmp", "w") as f:  # then rename: a kill mid-write can't truncate the results
            json.dump(res, f)
        os.replace(a.out + ".tmp", a.out)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save()  # a bad --out fails here, not after the first trunk
    for s in a.ns_steps:
        if all(set(a.arms or ["svd"]) <= set(res["cells"].get(f"c={c:g},ns={s}", {})) for c in a.c):
            continue  # svd is the last arm, so without --arms it stands for all of them
        seed_everything(seed, deterministic=False)  # only reseeds (the locks stay on), so a restart gets the same trunk
        trunk = train_trunk(cfg, a.data, a.inject, ns_steps=s)
        sha = hashlib.sha256(b"".join(w.numpy().tobytes() for w in trunk[1]["w"].values())).hexdigest()
        if res["trunks"].setdefault(str(s), sha) != sha:
            raise SystemExit(f"the rebuilt ns={s} trunk is not the one behind {a.out}: use a new --out")
        clean = {}  # the B* arms get no spike, so they don't depend on c: run them once per trunk
        for c in a.c:
            out = res["cells"].setdefault(f"c={c:g},ns={s}", dict(clean))
            run(trunk, a.data, a.inject, a.steps, c, k=a.k, rank=a.rank, ns_steps=s, only=a.arms, out=out, save=save)
            clean = {n: r for n, r in out.items() if n.startswith("B*")}


if __name__ == "__main__":
    main()
