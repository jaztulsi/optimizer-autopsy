"""One planted gradient spike, AdamW, and every defence forked from the same snapshot on the same batches.

    python -m research.autopsy.head_to_head --cfg research/experiments/proxy/config.yaml --data DIR \
        --inject 1000 --steps 300 --c 10 100 --out o.json        # GPU work: needs a go-ahead for the session

Arms: clean twin, no defence, ZClip, SPAM, v reset, m+v reset, RML undo (has the log), shock-null on v
(no log), shock-null plus an m reset (no log), and refocus-then-cut, an ORACLE that reads the clean twin, so it is an
upper bound and not a method.
The trunk's global clip is off, so only the arm's own defence meets the spike. The no-defence and clean arms are also
dated with localizer/isochron.py, and autopsy/refocus.py's echo is read at three pulse times.
"""

import argparse
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from research.autopsy import refocus, undo  # noqa: E402
from research.baselines import reset, spam, zclip  # noqa: E402
from research.harness.fork import fork_determinism_gate, run_fork  # noqa: E402
from research.harness.snapshot import capture  # noqa: E402
from research.harness.trunk import build_model_opt, train_forward  # noqa: E402
from research.localizer import isochron  # noqa: E402

AGES, PROBES, PULSES = (0, 2, 4, 8, 16), 8, (6, 10, 14)


def plant(at, c, kick, seed=0):
    """`grad_hook` adding dense Gaussian noise of c times each tensor's own gradient norm at step `at`."""

    def hook(step, micro, model):
        if step != at or micro:
            return
        gen = torch.Generator().manual_seed(seed)  # its own generator, so the run's RNG stream does not move
        for n, p in model.named_parameters():
            if p.grad is not None:
                kick[n] = torch.randn(p.shape, generator=gen).to(p.grad) * (c * p.grad.norm() / p.numel() ** 0.5)
                p.grad.add_(kick[n])

    return hook


def _state(model, opt):
    named = [(n, p) for n, p in model.named_parameters() if p in opt.state]
    return {n: [t.detach().clone() for t in (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])] for n, p in named}


def _dist(a, b):
    """Relative distance of w, m and v to the clean twin."""
    gap = [sum(float((a[n][i] - b[n][i]).double().pow(2).sum()) for n in b) for i in range(3)]
    return [(g / sum(float(b[n][i].double().pow(2).sum()) for n in b)) ** 0.5 for i, g in enumerate(gap)]


def _null(at, b1, b2, zero_m):
    def pre_step(step, ctx):
        if step == at:  # the top of the step after the spike: age 0
            for s in ctx["opt"].state.values():
                s["exp_avg_sq"].copy_(isochron.shock_null(s["exp_avg"], s["exp_avg_sq"], 0, b1, b2))
                if zero_m:
                    s["exp_avg"].zero_()

    return pre_step


def _refocus_cut(pulse, cut, clean, kick, eps=1e-8):
    """Reverse the spike's part of m at `pulse`, then at `cut` subtract the one direction P*kick from w."""

    def pre_step(step, ctx):
        if step not in (pulse, cut):
            return
        twin, opt = clean[step - 1], ctx["opt"]
        named = {n: p for n, p in ctx["model"].named_parameters() if n in kick}
        with torch.no_grad():
            if step == pulse:
                for n, p in named.items():
                    opt.state[p]["exp_avg"].copy_(2 * twin[n][1] - opt.state[p]["exp_avg"])
                return
            d = {n: kick[n] / (opt.state[p]["exp_avg_sq"].sqrt() + eps) for n, p in named.items()}
            dot = sum(float(((p - twin[n][0]) * d[n]).double().sum()) for n, p in named.items())
            a = dot / sum(float(d[n].double().pow(2).sum()) for n in d)
            for n, p in named.items():
                p.sub_(a * d[n])

    return pre_step


def train_trunk(cfg, data_dir, inj, device=None):
    """(cfg with the global clip off, snapshot at `inj`, ZClip state). Seed before calling."""
    cfg = {**cfg, "optim": {**cfg["optim"], "grad_clip": 0.0}}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, opt = build_model_opt(cfg, device)
    z = zclip.ZClip()
    train_forward(model, opt, cfg, data_dir, 0, inj, device, on_step=z.observer())
    return cfg, capture(model, opt, step=inj), z.state_dict()


def run(trunk, data_dir, inj, steps, c, *, p=6, device=None):
    cfg, snap, zstate = trunk
    b1, b2 = cfg["optim"]["betas"]
    after, pulse, cut, last = inj + 1, inj + p, inj + 2 * p - 2, inj + steps - 1
    kick, clean, log, out = {}, {}, undo.new_log(), {}
    gate = fork_determinism_gate(cfg, data_dir, snap, steps, device=device, seed=False)  # raises unless 0
    arms = {  # name: (spiked, pre_step, pre_opt_step)
        "B*": (False, None, None),
        "B0": (True, None, None),
        "ZClip": (True, None, zclip.as_pre_opt_step(zstate)),
        "SPAM": (True, None, spam.as_pre_opt_step(start=inj)),
        "v_reset": (True, reset.as_pre_step(after, reset.V_ONLY), None),
        "mv_reset": (True, reset.as_pre_step(after), None),
        "RML_undo": (True, undo.as_undo_pre_step(log, after), undo.as_record_hook(log, [inj], data_dir=data_dir)),
        "shock_null": (True, _null(after, b1, b2, False), None),
        "shock_null_m0": (True, _null(after, b1, b2, True), None),
        "refocus_cut_ORACLE": (True, _refocus_cut(pulse, cut, clean, kick), None),
    }
    for name, (spiked, pre_step, pre_opt) in arms.items():
        r = out[name] = {"dist": {}, "ratio": [], "date": {}}

        def on_step(step, info, name=name, r=r):
            model, opt = info["model"], info["opt"]
            s = [(q["exp_avg"], q["exp_avg_sq"]) for q in opt.state.values()]
            r["ratio"].append(
                sum(float(m.double().pow(2).sum()) for m, _ in s) / sum(float(v.double().sum()) for _, v in s)
            )
            if step in (after, pulse - 1, cut - 1, last):
                now = _state(model, opt)
                if name == "B*":
                    clean[step] = now
                r["dist"][step - inj] = _dist(now, clean[step])
            if name in ("B*", "B0") and step - inj in AGES:
                now, g2 = _state(model, opt), {}
                for k in range(PROBES):
                    for n, g in undo.clean_final_grads(model, cfg, data_dir, 10**6 + k).items():
                        g2[n] = g2.get(n, 0) + g.double() ** 2 / PROBES
                flat = [
                    torch.cat([x.double().flatten() for x in xs])
                    for xs in zip(*((now[n][1], now[n][2], g2[n]) for n in g2))
                ]
                r["date"][step - inj] = isochron.date(*flat, b1, b2)

        r["losses"] = run_fork(
            cfg, data_dir, snap, steps=steps, device=device, seed=False, on_step=on_step, pre_step=pre_step,
            pre_opt_step=pre_opt, grad_hook=plant(inj, c, kick) if spiked else None,
        )  # fmt: skip
        r["gap"] = sum(x - y for x, y in zip(r["losses"], out["B*"]["losses"]))
    pair = list(zip(out["B0"]["ratio"], out["B*"]["ratio"]))
    blind = next((t for t in range(1, steps) if pair[t][0] < pair[t][1] and pair[t - 1][0] >= pair[t - 1][1]), None)
    return {"gate": gate, "arms": out, "blind_step": blind, "blind_step_predicted": isochron.blind_age(b1, b2)}


def echo_peaks(trunk, data_dir, device=None, **kw):
    """{p: index of the largest |echo| after the pulse}. The kill rule wants 2p +- 2 in two of the three."""
    cfg, snap, _ = trunk
    peaks = {}
    for p in PULSES:
        e = refocus.run_echo(cfg, data_dir, snap, p, 3 * max(PULSES) + 2, device=device, **kw)["echo_along"]
        peaks[p] = max(range(p, len(e)), key=lambda k: abs(e[k]))
    return peaks


def show(res):
    for name, r in res["arms"].items():
        first, end = list(r["dist"].values())[0], list(r["dist"].values())[-1]
        print(
            f"{name:>19} gap={r['gap']:+.4f} after w/m/v="
            + "/".join(f"{x:.3g}" for x in first)
            + f" end w={end[0]:.4g}"
        )
    print("gate", res["gate"], "blind step", res["blind_step"], "predicted", round(res["blind_step_predicted"], 2))
    print("dates B0", res["arms"]["B0"]["date"], "clean", res["arms"]["B*"]["date"])


def main():
    from research.configs import load_config
    from research.harness.determinism import seed_everything

    ap = argparse.ArgumentParser()
    for name in ("--cfg", "--data", "--out"):
        ap.add_argument(name, required=True)
    ap.add_argument("--inject", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--c", type=float, nargs="+", default=[10.0, 100.0])
    a = ap.parse_args()
    cfg = load_config(a.cfg)
    seed_everything(cfg.get("seed", 1337), deterministic=True)
    trunk = train_trunk(cfg, a.data, a.inject)
    res = {f"c={c:g}": run(trunk, a.data, a.inject, a.steps, c) for c in a.c}
    for key, r in res.items():
        print(key)
        show(r)
    res["echo_peaks"] = {"lr_pulse": echo_peaks(trunk, a.data), "flip": echo_peaks(trunk, a.data, eps=0.0, flip=True)}
    print(res["echo_peaks"])
    with open(a.out, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
