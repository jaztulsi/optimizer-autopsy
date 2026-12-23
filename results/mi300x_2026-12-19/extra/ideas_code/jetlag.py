"""Jet lag (MASTER_DISCOVERY_PLAN B2): is a spiked run's weight distance to the clean run mostly delay?

    python -m research.autopsy.jetlag --config results/mi300x_2026-10-27/t1_pilot/config.yaml --data-dir $DATA \
        --instance $PREREG/s1_inj1000 --out results/jetlag      # GPU work, about 3 GPU-minutes per instance

For each time t after the spike, find the point s on the clean trajectory (linear between steps) nearest to
w_spiked(t). `lag` = t - s, `left` = that distance / the distance at s = t. Stop rule: left > 0.5 (most of the distance
is not delay). Readings of the plan: a "parameter group" is one tensor, plus "all" together; s runs from the fork to the
last t, so the largest t can't come out ahead of the clean run.
"""

import argparse
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from research.autopsy import from_prereg  # noqa: E402
from research.autopsy.probes import plant  # noqa: E402
from research.harness.fork import run_fork  # noqa: E402
from research.spikes.induce import induce  # noqa: E402

ARMS = ("B0", "Px10", "Px30")  # the real spike and the two planted doses, as named in the v3 results
TIMES = (20, 100, 200, 1000)


def _weights(model) -> dict:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


class Nearest:
    """Feed the clean trajectory step by step; keeps, per target and group, the nearest point on it."""

    def __init__(self, targets: dict, start: dict):
        self.targets, self.prev, self.k, self.best, self.same_time = targets, start, 0, {}, {}

    def step(self, now: dict) -> None:
        self.k += 1
        d = {n: now[n] - self.prev[n] for n in now}
        dd = {n: float(d[n].double().pow(2).sum()) for n in d}
        for t, x in self.targets.items():
            sums = {}
            for n in d:
                e = x[n] - self.prev[n]
                sums[n] = (float(e.double().pow(2).sum()), float((e.double() * d[n].double()).sum()), dd[n])
            sums["all"] = tuple(map(sum, zip(*sums.values())))
            for g, (ee, ed, gg) in sums.items():
                a = min(1.0, max(0.0, ed / gg)) if gg > 0 else 0.0
                dist = max(0.0, ee - 2 * a * ed + a * a * gg) ** 0.5
                if (t, g) not in self.best or dist < self.best[t, g][0]:
                    self.best[t, g] = (dist, self.k - 1 + a)
                if t == self.k:
                    self.same_time[t, g] = max(0.0, ee - 2 * ed + gg) ** 0.5
        self.prev = now

    def report(self) -> dict:
        out = {}
        for (t, g), (dist, s) in self.best.items():
            full = self.same_time[t, g]
            left = dist / full if full > 0 else None
            out.setdefault(t, {})[g] = {"distance": full, "lag": t - s, "left": left}
        return out


def run(cfg, data_dir, snap, ref, *, device, arms=ARMS, times=TIMES) -> dict:
    s = snap["step"]
    times = [t for t in times if t <= cfg["train"]["max_steps"] - s]
    steps = max(times)
    delta = from_prereg.spike_deltas(cfg, data_dir, snap, device)
    out = {}
    for name in arms:
        spike = induce("corrupt_batch", cfg, s, 1).pre_step if name == "B0" else None
        planted = None if name == "B0" else plant(delta, {s: float(name[2:])})
        targets = {}

        def keep(step, info, targets=targets):  # t = steps taken since the fork
            if step - s + 1 in times:
                targets[step - s + 1] = _weights(info["model"])

        losses = run_fork(
            cfg, data_dir, snap, steps=steps, device=device, seed=False,
            pre_step=spike, pre_opt_step=planted, on_step=keep,
        )  # fmt: skip
        from_prereg.check_replay(ref, name, losses)
        start = {n: snap["w"][n].to(device) for n in snap["w"]}
        near = Nearest(targets, start)
        clean = run_fork(
            cfg, data_dir, snap, steps=steps, device=device, seed=False,
            on_step=lambda step, info, near=near: near.step(_weights(info["model"])),
        )  # fmt: skip
        from_prereg.check_replay(ref, "B*", clean)
        out[name] = near.report()
        for t, groups in sorted(out[name].items()):
            a = groups["all"]
            print(f"{name} t={t}: left {a['left']:.3f}, lag {a['lag']:.1f} steps, distance {a['distance']:.4g}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="jet lag from two forks")
    for flag in ("--config", "--data-dir", "--instance"):
        ap.add_argument(flag, required=True)
    ap.add_argument("--out", default="results/jetlag")
    a = ap.parse_args(argv)
    from_prereg.preflight()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ref, cfg, snap = from_prereg.setup(a.config, a.instance, a.data_dir, first=True, device=device)
    res = run(cfg, a.data_dir, snap, ref, device=device)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, os.path.basename(a.instance.rstrip("/")) + ".json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
