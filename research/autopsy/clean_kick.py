"""Clean-kick test, one seed: does an LR kick followed by a memory repair beat spending the same LR smoothly?

    python -m research.autopsy.clean_kick --config research/experiments/proxy/config.yaml \
        --data-dir data/proxy --out results/clean_kick      # GPU work: needs a go-ahead for the session

Spec: docs/research/spec_clean_kick.md, revisions 1-5. Exploratory, outside prereg-v3. Built: stage 0 (LR kicks,
beta1 dips, the two beta2 arms), the ringdown meter (D) and stage 1 (the nine arms at beta2 0.95 and 0.999, with the swap
and old-memory arms F1-F3 and the plus/minus twins (E) at 0.95). D takes its frequency from the 1.10 tap.

Readings of the spec, not stated there: a stage 0 arm "returns" if its last step is back under the 0.05 rise, and T is
the number of steps until it stays under; k and the repair delay are picked separately at each fork point.
"""

import argparse
import itertools
import json
import math
import os
import statistics
import subprocess
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from research.analysis.eval import heldout_steps, horizon_probe, val_loss  # noqa: E402
from research.autopsy.probes import data_order  # noqa: E402
from research.harness.fork import compose, fork_determinism_gate, run_fork  # noqa: E402
from research.harness.schedule import lr_at  # noqa: E402
from research.harness.snapshot import capture  # noqa: E402
from research.harness.trunk import build_model_opt, run_trunk  # noqa: E402
from research.spikes.induce import induce  # noqa: E402

SEED, BETAS = 1, (0.9, 0.95)
FORKS, KICKS, DIPS_B1, DIPS_B2 = (160, 1000), (3, 10, 30), (0.5, 0.0), (0.99, 0.995)
B2_STAGE1 = (0.95, 0.999)
HORIZONS = (1, 11, 50, 150, 500)
RISE, MARGIN, MIN_DELAY = 0.05, 0.0047, 10
TAP_FORKS, TWIN_HORIZONS = (160, 400, 700, 1000), (50, 150, 500)


def response(losses, clean, rise=RISE):
    """(counts, T): the arm rises at least `rise` above clean and is back under it by the last step."""
    over = [i for i, (a, b) in enumerate(zip(losses, clean)) if not a - b < rise]  # a NaN counts as over
    if not over:
        return False, 0
    T = over[-1] + 1
    return T < len(losses), T


def paired_repair(m, v, v_saved):
    """(m_new, v_new, share of coordinates where v fell): v_new = min(v, v_saved), m shrunk by sqrt(v_new / v)."""
    v_new = torch.minimum(v, v_saved)
    r = torch.where(v_new > 0, (v_new / v).sqrt(), torch.zeros_like(v))  # v_new = 0 covers 0/0
    return r * m, v_new, float((v_new < v).double().mean())


def grab(model, opt):
    """{name: (w, m, v)} copies."""
    return {
        n: (p.detach().clone(), opt.state[p]["exp_avg"].clone(), opt.state[p]["exp_avg_sq"].clone())
        for n, p in model.named_parameters()
        if p in opt.state
    }


def keep_at(tops, out):
    """`on_step` storing the state at the TOP of each step in `tops` (that is, after the step before it)."""

    def on_step(step, info):
        if step + 1 in tops:
            out[step + 1] = grab(info["model"], info["opt"])

    return on_step


def at_step(at, edit):
    """`pre_step` running `edit(name, p, state)` once on every parameter, at the top of step `at`."""

    def pre_step(step, ctx):
        if step != at:
            return
        with torch.no_grad():
            for n, p in ctx["model"].named_parameters():
                if p in ctx["opt"].state:
                    edit(n, p, ctx["opt"].state[p])

    return pre_step


def dip(s, length, beta1=None, beta2=None):
    """`pre_step` switching beta1 and/or beta2 for steps [s, s + length), and back after."""

    def pre_step(step, ctx):
        on = s <= step < s + length
        b1, b2 = ctx["cfg"]["optim"]["betas"]
        for g in ctx["opt"].param_groups:
            g["betas"] = (beta1 if on and beta1 is not None else b1, beta2 if on and beta2 is not None else b2)

    return pre_step


def smooth_lr(cfg, s, k, steps=500):
    """`pre_step` spending the kick's extra LR evenly: every step from s runs at lr * (1 + (k - 1) / steps)."""

    def pre_step(step, ctx):
        if step >= s:
            for g in ctx["opt"].param_groups:
                g["lr"] = lr_at(step, cfg) * (1 + (k - 1) / steps)

    return pre_step


def noise_edit(clean, kicked, seed=SEED):
    """Edit adding seeded Gaussian noise to w, per tensor with the norm of w(kick) - w(clean) in `clean`, `kicked`."""
    gen = torch.Generator().manual_seed(seed)  # its own generator: the run's RNG stream does not move

    def edit(n, p, state):
        z = torch.randn(p.shape, generator=gen).to(p)
        p.add_(z * ((kicked[n][0] - clean[n][0]).norm() / z.norm()))

    return edit


def repair_edit(snap, shares):
    def edit(n, p, state):
        m, v = state["exp_avg"], state["exp_avg_sq"]
        m_new, v_new, share = paired_repair(m, v, snap["v"][n].to(v))
        m.copy_(m_new)
        v.copy_(v_new)
        shares.append((share, p.numel()))

    return edit


def swap_edit(src, w=False, mv=False):
    """Overwrite w and/or (m, v) with the values in `src` = {name: (w, m, v)}; Adam's step counter is untouched."""

    def edit(n, p, state):
        if w:
            p.copy_(src[n][0])
        if mv:
            state["exp_avg"].copy_(src[n][1])
            state["exp_avg_sq"].copy_(src[n][2])

    return edit


def prime(cfg, data_dir, forks, device):
    """{s: snapshot after s steps} from one trunk run."""
    snaps = {}

    def on_step(step, info):
        if step + 1 in forks:
            snaps[step + 1] = capture(info["model"], info["opt"], step=step + 1)

    # deterministic=False only skips re-setting the flags main() already set; the seed and the init are the same
    run_trunk(cfg, data_dir, steps=max(forks), on_step=on_step, deterministic=False, device=device)
    return snaps


def _with(cfg, *, betas, max_steps):
    return {**cfg, "optim": {**cfg["optim"], "betas": list(betas)}, "train": {**cfg["train"], "max_steps": max_steps}}


def stage0(cfg, data_dir, snaps, device, steps=200, dip_len=20, long_len=100):
    out = {}
    for s, snap in snaps.items():
        c = _with(cfg, betas=BETAS, max_steps=s + steps)

        def fork(pre_step=None, c=c, snap=snap):
            return run_fork(c, data_dir, snap, steps=steps, device=device, seed=False, pre_step=pre_step)

        arms = {"clean": {"losses": fork()}}

        def add(name, pre_step, arms=arms, fork=fork):
            losses = fork(pre_step)
            counts, T = response(losses, arms["clean"]["losses"])
            arms[name] = {"losses": losses, "counts": counts, "T": T}

        for k in KICKS:
            add(f"kick{k}", induce("lr_bump", c, s, 1, factor=k).pre_step)
        switches = {f"b1={b}": {"beta1": b} for b in DIPS_B1}
        if s == max(snaps):  # the two-knob test runs at the later fork point only
            switches |= {f"b2={b}": {"beta2": b} for b in DIPS_B2}
        for name, kw in switches.items():
            add(name, dip(s, dip_len, **kw))
        if s == max(snaps) and not any(arms[n]["counts"] for n in switches):
            for name, kw in switches.items():
                add(f"{name} x{long_len}", dip(s, long_len, **kw))
        out[s] = arms
    return out


def pick(arms):
    """(smallest counting k, repair delay), or None if no k counts."""
    for k in KICKS:
        if arms[f"kick{k}"]["counts"]:
            return k, max(MIN_DELAY, arms[f"kick{k}"]["T"])
    return None


def _flat(tensors):
    return torch.cat([t.detach().reshape(-1).cpu() for t in tensors])


def peak_bin(y, fade=0.9):
    """Highest-frequency spectral peak of y(t) * fade^(-t/2) at least 10x the median power, or None."""
    y = y.double() * fade ** (-torch.arange(len(y), dtype=torch.float64) / 2)
    power = torch.fft.rfft(y * torch.hann_window(len(y), dtype=torch.float64)).abs().square()
    loud, p = 10 * float(power.median()), power.tolist() + [0.0]
    peaks = [i for i in range(1, len(power)) if p[i] >= loud and p[i] > p[i - 1] and p[i] >= p[i + 1]]
    return max(peaks) if peaks else None


def eta_h(bin_, n, b1=0.9):
    """lr * preconditioned curvature of the mode that rings at bin `bin_` of `n` steps."""
    return (1 + b1 - 2 * math.sqrt(b1) * math.cos(2 * math.pi * bin_ / n)) / (1 - b1)


def ringdown(cfg, data_dir, snap, device, steps=60):
    """D, the ringdown meter: two small LR taps against clean. Returns the halving check, the predicted step-(s+1)
    loss rise per kick, and the ringing frequency. g and u are `p.grad` at `grad_hook`, so before the global clip."""
    s = snap["step"]
    c = _with(cfg, betas=BETAS, max_steps=s + steps)

    def tap(factor):
        ws, grads = [], []

        def grad_hook(step, micro, model):
            if step == s + 1:
                grads.append(_flat(p.grad for p in model.parameters()).double())

        def on_step(step, info):  # ws[t] = weights at the top of step s + 1 + t
            ws.append(_flat(info["model"].parameters()))

        pre = induce("lr_bump", c, s, 1, factor=factor).pre_step
        run_fork(
            c, data_dir, snap, steps=steps, device=device, seed=False,
            pre_step=pre, grad_hook=grad_hook, on_step=on_step,
        )  # fmt: skip
        return ws, sum(grads) / len(grads)

    # ponytail: 3 x 60 weight copies in host RAM (about 9 GB on the proxy model); stream them if that is too much
    (w0, g), (w1, g1), (w2, g2) = tap(1.0), tap(1.10), tap(1.05)
    x1 = [(a - b).double() for a, b in zip(w1, w0)]
    x2 = [(a - b).double() for a, b in zip(w2, w0)]
    halving = max(float((a - 2 * b).norm() / a.norm()) for a, b in zip(x1[:21], x2[:21]))
    out = {"halving": halving, "ok": bool(halving <= 0.2)}
    if not out["ok"]:
        return out
    u1, u2 = g1 - g, g2 - g
    gx, ux = float(g @ x1[0]), float(u1 @ x1[0])
    out["predicted_rise"] = {k: (k - 1) / 0.1 * gx + 0.5 * ((k - 1) / 0.1) ** 2 * ux for k in KICKS}
    bins = [peak_bin(torch.stack([u @ x for x in xs])) for u, xs in ((u1, x1), (u2, x2))]
    out["bins"] = bins
    clear = None not in bins and abs(bins[0] - bins[1]) <= 1
    out["eta_h"] = eta_h(bins[0], steps) if clear else None
    return out


def score_ringdown(tap, stage0_out, picked, forks):
    """D's two pass rules, judged separately, over the stage 0 fork points."""
    size, freq = [], []
    for s in forks:
        t, arms = tap[s], stage0_out[s]
        k = picked[s][0] if picked[s] else max(KICKS)
        rise = arms[f"kick{k}"]["losses"][1] - arms["clean"]["losses"][1]  # step s+1, not the 200-step peak
        size.append(bool(t["ok"] and rise > 0 and 0.5 <= t["predicted_rise"][k] / rise <= 2))
        eh = t.get("eta_h")
        freq.append(
            eh is not None and all((eh > thr) == arms[f"b1={b}"]["counts"] for b, thr in zip(DIPS_B1, (6, 2)))
        )
    return {"size_pass": all(size), "frequency_pass": all(freq)}


def mean_weights(a, b):
    return {n: (a[n] + b[n]) / 2 for n in a}


def twin_report(cfg, data_dir, weights, arms, val, device):
    """E: held-out loss of the twins' mean weights, minus clean, per horizon, beside the six shuffled-run pairs."""
    model, _ = build_model_opt(cfg, device)
    batch = cfg["train"]["batch_size"]

    def loss(w):
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(w[n])
        return val_loss(model, data_dir, val, batch)

    out = {}
    for h in weights["kick"]:
        clean = arms["clean"]["val"][h]
        pairs = [loss(mean_weights(weights[f"order{i}"][h], weights[f"order{j}"][h])) - clean
                 for i, j in itertools.combinations((1, 2, 3, 4), 2)]  # fmt: skip
        avg = loss(mean_weights(weights["kick"][h], weights["minus"][h])) - clean
        both = (arms["kick"]["val"][h] + arms["minus"]["val"][h]) / 2 - clean
        control = sum(pairs) / len(pairs)
        out[h] = {
            "average": avg,
            "control": control,
            "mean_of_losses": both,
            "pass": bool(avg < -MARGIN and control - avg > MARGIN),
        }
    return out


def stage1_fork(cfg, data_dir, snap, k, delay, val, *, oracle_arms, device, steps=500, horizons=HORIZONS):
    """Every stage 1 arm from one fork point. Returns ({arm: {losses, val}} with `val` keyed by horizon, E's twin
    report or None). `oracle_arms` (beta2 = 0.95 only) adds F1-F3 and the minus twin."""
    s, r = snap["step"], snap["step"] + 1 + delay
    c = _with(cfg, betas=cfg["optim"]["betas"], max_steps=s + steps)
    horizons = [h for h in horizons if h <= steps]
    twin_h = [h for h in horizons if h in TWIN_HORIZONS] or horizons[-1:]
    out, clean, kicked, shares, weights = {}, {}, {}, [], {}

    def run(name, pre_step=None, keep=None):
        got = {}
        on_step = horizon_probe(data_dir, val, c["train"]["batch_size"], [s + h - 1 for h in horizons], got)
        if oracle_arms and (name in ("kick", "minus") or name.startswith("order")):

            def keep_w(step, info, ws=weights.setdefault(name, {})):
                if step - s + 1 in twin_h:
                    ws[step - s + 1] = {n: p.detach().clone() for n, p in info["model"].named_parameters()}

            keep = compose(keep, keep_w)
        losses = run_fork(
            c,
            data_dir,
            snap,
            steps=steps,
            device=device,
            seed=False,
            pre_step=pre_step,
            on_step=compose(on_step, keep),
        )
        out[name] = {"losses": losses, "val": {h: got[s + h - 1] for h in horizons}}

    kick = induce("lr_bump", c, s, 1, factor=k).pre_step
    run("clean", keep=keep_at({s + 1, r}, clean))
    run("kick", kick, keep=keep_at({s + 1, r}, kicked))
    run("kick_repair", compose(kick, at_step(r, repair_edit(snap, shares))))
    out["kick_repair"]["v_fell"] = sum(x * n for x, n in shares) / sum(n for _, n in shares)
    run("smooth_lr", smooth_lr(c, s, k, steps))
    run("noise", at_step(s + 1, noise_edit(clean[s + 1], kicked[s + 1])))
    for seed in (1, 2, 3, 4):
        run(f"order{seed}", data_order(seed, s, c, data_dir))
    if oracle_arms:
        old = {n: (None, snap["m"][n], snap["v"][n]) for n in snap["m"]}
        run("F1_swap_ceiling", compose(kick, at_step(r, swap_edit(clean[r], mv=True))))
        run("F2_reverse_swap", compose(kick, at_step(r, swap_edit(clean[r], w=True))))
        run("F3_old_memory", compose(kick, at_step(r, swap_edit(old, mv=True))))
        # E: the same kick with LR factor 2 - k (negative for k > 2, so this one step goes backward)
        run("minus", induce("lr_bump", c, s, 1, factor=2 - k).pre_step)
    return out, twin_report(c, data_dir, weights, out, val, device) if oracle_arms else None


def verdict(arms, end):
    """The go rule at horizon `end`. A nonfinite arm compares False, so it can't pass."""
    val = {name: a["val"][end] for name, a in arms.items()}
    orders = [val[f"order{i}"] for i in (1, 2, 3, 4)]
    margin = max(MARGIN, statistics.stdev(orders)) if all(map(math.isfinite, orders)) else MARGIN
    return {
        "excluded": not math.isfinite(val["clean"]),
        "margin": margin,
        "minus_clean": {n: x - val["clean"] for n, x in val.items()},
        "go": bool(val["smooth_lr"] - val["kick_repair"] > margin and val["kick_repair"] < val["kick"]),
    }


def run(
    cfg, data_dir, out_path, *, device, forks=FORKS, tap_forks=TAP_FORKS, steps0=200, steps1=500, tap_steps=60,
    gate_steps=50,
):  # fmt: skip
    cfg = {**cfg, "seed": SEED}
    val = heldout_steps(data_dir, cfg["train"]["batch_size"], cfg["model"]["block_size"])
    res = {"config": cfg, "val_slots": val, "stage1": {}, "verdict": {}, "twins": {}}

    def dump():  # ponytail: no resume, the whole run is about 0.3 GPU-h; partial arms stay on disk
        with open(out_path, "w") as f:
            json.dump(res, f)

    for b2 in B2_STAGE1:
        c = _with(cfg, betas=(BETAS[0], b2), max_steps=max(forks) + steps1)
        main_b2 = b2 == B2_STAGE1[0]
        snaps = prime(c, data_dir, sorted({*forks, *(tap_forks if main_b2 else ())}), device)
        if main_b2:
            res["gate"] = fork_determinism_gate(c, data_dir, snaps[max(forks)], gate_steps, device=device, seed=False)
            # D first: its predictions are on disk before any stage 0 kick has run
            res["ringdown"] = {s: ringdown(c, data_dir, snaps[s], device, steps=tap_steps) for s in tap_forks}
            dump()
            res["stage0"] = stage0(c, data_dir, {s: snaps[s] for s in forks}, device, steps=steps0)
            res["picked"] = {s: pick(a) for s, a in res["stage0"].items()}  # 0.999 reuses 0.95's k and delay
            if set(forks) <= set(tap_forks):
                res["ringdown_rule"] = score_ringdown(res["ringdown"], res["stage0"], res["picked"], forks)
            dump()
            print("stage 0 picked (k, delay):", res["picked"], flush=True)
        for s, picked in res["picked"].items():
            if picked is None:
                continue
            k, delay = picked
            key = f"b2={b2},s={s}"
            arms, twins = stage1_fork(
                c, data_dir, snaps[s], k, delay, val, oracle_arms=main_b2, device=device, steps=steps1
            )
            if twins:
                res["twins"][key] = twins
            end = max(arms["clean"]["val"])
            res["stage1"][key] = arms
            res["verdict"][key] = verdict(arms, end)
            # the spec asks for this to be reported: had the kicked run returned to clean by the repair?
            gap = arms["kick"]["losses"][1 + delay] - arms["clean"]["losses"][1 + delay]
            res["verdict"][key]["returned_by_repair"] = bool(gap < RISE)
            dump()
            print(key, "go" if res["verdict"][key]["go"] else "no", res["verdict"][key]["minus_clean"], flush=True)
    dump()
    return res


def main(argv=None):
    from research.configs import load_config
    from research.data.prepare import resolve_data_dir
    from research.harness.determinism import seed_everything

    ap = argparse.ArgumentParser(description="clean-kick test, one seed")
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default="results/clean_kick")
    a = ap.parse_args(argv)
    # in a child process: check_env touches the GPU and seed_everything must come before any CUDA work
    subprocess.run([sys.executable, "-c", "from research.harness.preflight import check_env; check_env()"], check=True)
    cfg = load_config(a.config)
    seed_everything(SEED, deterministic=True)
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run(cfg, a.data_dir or resolve_data_dir("proxy"), os.path.join(a.out, "clean_kick.json"), device=device)


if __name__ == "__main__":
    main()
