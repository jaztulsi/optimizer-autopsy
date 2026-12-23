"""Raw excess of m^2 and v over the healthy level, on clean and spiked proxy forks, to set the isochron threshold T.

Exploratory, never run on a GPU. Run from a checkout of research/master-discovery-plan (0e3371f), one process per seed:

    PYTHONPATH=. python iso_calib.py --cfg research/experiments/proxy/config.yaml --data DIR --seed 1 --out iso_s1.json

Set T on the clean rows (c = 0) of some seeds, then read false dates and age errors on the other seeds. Any T can be
applied afterwards, because the date depends only on the two saved numbers em and ev.
"""

import argparse
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from research.autopsy import head_to_head as h  # noqa: E402
from research.autopsy import undo  # noqa: E402
from research.configs import load_config  # noqa: E402
from research.harness.determinism import seed_everything  # noqa: E402
from research.harness.fork import run_fork  # noqa: E402
from research.localizer import isochron as iso  # noqa: E402

AGES = (0, 1, 2, 4, 6, 8, 12, 16, 20, 24)

ap = argparse.ArgumentParser()
for name in ("--cfg", "--data", "--out"):
    ap.add_argument(name, required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--inject", type=int, nargs="+", default=[500, 1000, 2000])
ap.add_argument("--c", type=float, nargs="+", default=[0, 3, 10, 30, 100])
a = ap.parse_args()

base = {**load_config(a.cfg), "seed": a.seed}
seed_everything(a.seed, deterministic=True)
rows = []
for inj in a.inject:
    torch.manual_seed(a.seed)  # same init for every inject step
    cfg, snap, _ = h.train_trunk(base, a.data, inj)
    b1, b2 = cfg["optim"]["betas"]
    for c in a.c:

        def on_step(step, info, inj=inj, c=c, cfg=cfg):
            if step - inj not in AGES:
                return
            now, g2 = h._state(info["model"], info["opt"]), {}
            for k in range(h.PROBES):
                for n, g in undo.clean_final_grads(info["model"], cfg, a.data, 10**6 + k).items():
                    g2[n] = g2.get(n, 0) + g.double() ** 2 / h.PROBES
            m, v, g = (
                torch.cat([x.double().flatten() for x in xs])
                for xs in zip(*((now[n][1], now[n][2], g2[n]) for n in g2))
            )
            em, ev = iso.excess(m, v, g, b1)
            rows.append({"seed": a.seed, "inj": inj, "c": c, "age": step - inj, "em": em, "ev": ev})
            print(rows[-1], flush=True)

        hook = h.plant(inj, c, {}, seed=a.seed) if c else None
        run_fork(cfg, a.data, snap, steps=max(AGES) + 1, seed=False, on_step=on_step, grad_hook=hook)
    with open(a.out, "w") as f:  # after every inject step, so a cut-off run still leaves data
        json.dump(rows, f)
