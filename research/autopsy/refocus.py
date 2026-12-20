"""Training refocusing (a spin echo for optimizer state). Derivation: docs/research/tracks/job_b/selected_hypothesis.md.

A spike kicks every mode of the momentum-weight system at once. Each mode rings at its own frequency, so the summed
displacement along the spike's own gradient fades in a few steps although each mode still rings. A second, unrelated
pulse at step p makes the modes line up again at step 2p + 1.

Part 1 is the frozen-preconditioner model (numpy). Part 2 runs the same four arms on the real loop through `run_fork`,
which is imported and never changed.

    python -m research.autopsy.refocus --cfg research/experiments/proxy/config.yaml \
        --data DIR --snapshot S.pt --out o.json
"""

import argparse
import json

import numpy as np

ARMS = {"clean": (0, 0), "kick": (1, 0), "pulse": (0, 1), "both": (1, 1)}  # (kicked?, pulsed?)


# --- Part 1: the model -------------------------------------------------------------------------------------------


def mode_e(omega, b1):
    """The sharpness e = lr * (preconditioned curvature) of the mode that rings at `omega` radians per step."""
    return (1 + b1 - 2 * np.sqrt(b1) * np.cos(omega)) / (1 - b1)


def displacement(e, kick, steps, b1, p=None, eps=0.0, flip=False):
    """Twin difference y[t, mode] for t = 0..steps after a kick to the gradient of step 0. The pulse acts in step p:
    the LR is (1 + eps) times larger, or (flip) the momentum changes sign first."""
    y, n, out = np.zeros_like(e), np.zeros_like(e), []
    for t in range(steps):
        out.append(y)
        if flip and t == p:
            n = -n
        n = b1 * n + (1 - b1) * (e * y + (kick if t == 0 else 0.0))
        y = y - (1 + eps if t == p else 1) * n
    return np.array([*out, y])


def contrast(both, pulse, kick, clean):
    """What exists only when kick and pulse are both present."""
    return (np.asarray(both) - np.asarray(pulse)) - (np.asarray(kick) - np.asarray(clean))


def model_echo(e, kick, steps, b1, p, eps):
    """The echo read along the kick, sum over modes of kick * deviation. The clean twin is 0 in a linear model."""
    free = displacement(e, kick, steps, b1)
    return contrast(displacement(e, kick, steps, b1, p, eps), 0 * free, free, 0 * free) @ kick


def coherence(y, kick):
    """Share of the displacement that lies along the kick (cosine squared), per step. 1 means one known direction."""
    return (y @ kick) ** 2 / np.maximum((kick**2).sum() * (y**2).sum(1), 1e-300)


# --- Part 2: the real loop ---------------------------------------------------------------------------------------


def arm_hooks(cfg, t0, p, size, eps, flip, out):
    """(pre_step, pre_opt_step, on_step) for one arm. `size` scales the gradient of step t0 by 1 + size; the pulse
    acts in step t0 + p. out["along"] gets g.(w_t - w_t0) after every step, with g the unscaled gradient of step t0."""
    from research.harness.schedule import lr_at

    def pre_step(step, ctx):
        for group in ctx["opt"].param_groups:  # set every step, so a pulse lasts one step with or without a schedule
            group["lr"] = lr_at(step, cfg) * (1 + eps if step == t0 + p else 1)
        if flip and step == t0 + p:
            for state in ctx["opt"].state.values():
                state["exp_avg"].neg_()

    def pre_opt_step(step, ctx):
        if step == t0:
            params = [q for q in ctx["model"].parameters() if q.grad is not None]
            out["ref"] = [(q, q.detach().double().clone(), q.grad.detach().double().clone()) for q in params]
            for q in params:
                q.grad.mul_(1 + size)

    def on_step(step, info):
        out["along"].append(sum(float(((q.detach().double() - w0) * g).sum()) for q, w0, g in out["ref"]))

    return pre_step, pre_opt_step, on_step


def run_echo(cfg, data_dir, snap, p, steps, size=0.5, eps=1.0, flip=False, device=None):
    """Four forks from one snapshot on the same batches. Index k of each series is the state after step t0 + k, which
    is t = k + 1 in the model, so the echo is expected near index 2p. Call the determinism gate first."""
    from research.harness.fork import run_fork

    t0, res = snap["step"], {}
    for name, (kicked, pulsed) in ARMS.items():
        out = {"along": []}
        pre, pre_opt, on = arm_hooks(cfg, t0, p, size * kicked, eps * pulsed, flip and pulsed, out)
        loss = run_fork(
            cfg, data_dir, snap, steps=steps, device=device, seed=False, pre_step=pre, pre_opt_step=pre_opt, on_step=on
        )
        res[name] = {"loss": loss, "along": out["along"]}
    for key in ("loss", "along"):
        res[f"echo_{key}"] = contrast(*(res[a][key] for a in ("both", "pulse", "kick", "clean"))).tolist()
        res[f"free_{key}"] = (np.array(res["kick"][key]) - np.array(res["clean"][key])).tolist()
    return res


def main():
    import yaml

    from research.harness.determinism import seed_everything
    from research.harness.fork import fork_determinism_gate
    from research.harness.snapshot import load

    ap = argparse.ArgumentParser()
    for name in ("--cfg", "--data", "--snapshot", "--out"):
        ap.add_argument(name, required=True)
    ap.add_argument("--p", type=int, nargs="+", default=[6, 10, 14])
    ap.add_argument("--size", type=float, default=0.5)
    ap.add_argument("--eps", type=float, default=1.0)
    a = ap.parse_args()
    with open(a.cfg) as f:
        cfg = yaml.safe_load(f)
    seed_everything(cfg.get("seed", 1337), deterministic=True)  # the first CUDA touch of the process
    snap, steps = load(a.snapshot), 3 * max(a.p) + 2
    res = {"args": vars(a), "gate": fork_determinism_gate(cfg, a.data, snap, steps, seed=False)}  # raises unless 0
    for p in a.p:
        res[f"lr_pulse_p{p}"] = run_echo(cfg, a.data, snap, p, steps, a.size, a.eps)
        res[f"flip_p{p}"] = run_echo(cfg, a.data, snap, p, steps, a.size, eps=0.0, flip=True)
    with open(a.out, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
