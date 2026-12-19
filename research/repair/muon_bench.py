"""Head-to-head on one planted spike under Muon: B0, B*, ZClip, SPAM, resets, RML undo, deflate, cut, exact SVD.

    python -m research.repair.muon_bench --cfg research/experiments/proxy/config.yaml \
        --data DIR --inject 1000 --steps 300 --c 30 300 3000 --ns-steps 5 3 --out out.json

GPU work: needs Jasraj's go-ahead for the session. Every arm runs with the trunk's global clip off, so only the
arm's own defence meets the spike. All arms share one Muon trunk per --ns-steps value.
"""

from __future__ import annotations

import argparse
import json
import os
from functools import partial

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from research.autopsy import undo  # noqa: E402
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


def run(trunk, data_dir, inj, steps, c, *, k=1, rank=1, ns_steps=5, device=None, only=None):
    """Fork every arm from `trunk`. Returns {arm: {losses, lift, gap}}, where `lift` is the stall meter of the
    spiked matrix and `gap` the summed loss difference to the arm's own clean run."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg, snap, zstate = trunk
    out = {}
    for name, (mode, spiked, pre_step, base) in arms(data_dir, inj, zstate).items():
        if only and name not in only:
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
        out[name] = {"losses": losses, "lift": lift}
    if "B*" in out and "B*_again" in out and out["B*"] != out["B*_again"]:
        raise RuntimeError("two clean forks differ: no gap below can be trusted")
    for name, r in out.items():
        clean = out.get("B*_svd" if name.endswith("svd") else "B*")
        if clean:
            r["gap"] = sum(a - b for a, b in zip(r["losses"], clean["losses"]))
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
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config(a.cfg)
    seed_everything(cfg.get("seed", 1337), deterministic=True)
    res = {}
    for s in a.ns_steps:
        trunk = train_trunk(cfg, a.data, a.inject, ns_steps=s)
        for c in a.c:
            res[f"c={c:g},ns={s}"] = run(trunk, a.data, a.inject, a.steps, c, k=a.k, rank=a.rank, ns_steps=s)
    with open(a.out, "w") as f:
        json.dump(res, f)
    for key, r in res.items():
        for name, x in r.items():
            print(f"{key:>18} {name:>12} gap={x.get('gap', float('nan')):+.4f} stalled={sum(v < 1 for v in x['lift'])}")


if __name__ == "__main__":
    main()
