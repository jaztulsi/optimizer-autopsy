"""RML undo vs ZClip vs doing nothing, on several seeds: the short, resumable cut of autopsy/head_to_head.py.

    python -m research.autopsy.h2h_seeds --cfg research/experiments/proxy/config.yaml --data DIR --seed 1 --out s1.json
    python -m research.autopsy.h2h_seeds --score s1.json s2.json ... s7.json        # reads files only, no GPU

The first line is GPU work: it needs a go-ahead for the session. Spike, ZClip, undo, steps (1000, 1800), doses (10, 100)
and fork length (300) are head_to_head.py's, so its one seed (1337) can be read next to these. The seed sets the
trunk and the spike's noise. Each seed trains one trunk, forks 8 runs per step, and rewrites --out after every run; the
same command again skips the finished ones.

Rule, written on 2026-12-20 before any run (exploratory, not preregistered): per seed, x = the rival's summed training
loss minus RML undo's. RML undo "beats" a rival only if the exact one-sided sign-flip p is <= 0.025 in all four cells
(step x dose). That needs at least 6 seeds. The held-out loss at the end of the fork is shown too, and decides nothing.
"""

import argparse
import hashlib
import json
import math
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from research.analysis.eval import heldout_steps, horizon_probe  # noqa: E402
from research.analysis.stats import sign_flip_p  # noqa: E402
from research.autopsy import undo  # noqa: E402
from research.autopsy.head_to_head import plant  # noqa: E402
from research.autopsy.mve import _resume_mismatch, _stamp  # noqa: E402
from research.baselines import zclip  # noqa: E402
from research.harness.fork import run_fork  # noqa: E402
from research.harness.snapshot import capture  # noqa: E402
from research.harness.trunk import build_model_opt, train_forward  # noqa: E402

INJECTS, DOSES, STEPS = (1000, 1800), (10.0, 100.0), 300


def arms(data_dir, inj, zstate, doses):
    """[(name, dose, pre_step, pre_opt_step)] in run order. B*_again is the gate: it must equal B*."""
    out = [("B*", None, None, None), ("B*_again", None, None, None)]
    for c in doses:
        log = undo.new_log()
        record = undo.as_record_hook(log, [inj], data_dir=data_dir)
        out += [
            ("B0", c, None, None),
            ("ZClip", c, None, zclip.as_pre_opt_step(zstate)),
            ("RML_undo", c, undo.as_undo_pre_step(log, inj + 1), record),
        ]
    return out


def key(inj, name, c=None):
    return f"{inj}|{name}" + (f"|c={c:g}" if c else "")


def run(cfg, data_dir, res, save, *, injects=INJECTS, doses=DOSES, steps=STEPS, device=None):
    """Fill res["runs"] with {key: {"losses", "val"}}, calling `save()` after each run. Seed before calling."""
    cfg = {**cfg, "optim": {**cfg["optim"], "grad_clip": 0.0}}  # only the arm's own defence meets the spike
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    batch = cfg["train"]["batch_size"]
    slots = heldout_steps(data_dir, batch, cfg["model"]["block_size"])
    model, opt = build_model_opt(cfg, device)
    z, at, trunks = zclip.ZClip(), 0, []
    for inj in injects:
        train_forward(model, opt, cfg, data_dir, at, inj - at, device, on_step=z.observer())
        at, snap = inj, capture(model, opt, step=inj)
        sha = hashlib.sha256(b"".join(snap[k][n].numpy().tobytes() for k in "wmv" for n in snap[k])).hexdigest()
        if res["trunks"].setdefault(str(inj), sha) != sha:
            raise SystemExit(f"the rebuilt trunk differs at step {inj}: a resume would mix runs; use a new --out")
        trunks.append((inj, snap, z.state_dict()))
    del model, opt
    for inj, snap, zstate in trunks:
        for name, c, pre_step, pre_opt in arms(data_dir, inj, zstate, doses):
            k, end, val = key(inj, name, c), inj + steps - 1, {}
            if k not in res["runs"]:
                losses = run_fork(
                    cfg, data_dir, snap, steps=steps, device=device, seed=False, pre_step=pre_step,
                    pre_opt_step=pre_opt, grad_hook=plant(inj, c, {}, seed=cfg["seed"]) if c else None,
                    on_step=horizon_probe(data_dir, slots, batch, [end], val),
                )  # fmt: skip
                res["runs"][k] = {"losses": losses, "val": val[end]}
                save()
                print(f"{k} sum={sum(losses):.4f} val={val[end]:.4f}", flush=True)
            if name == "B*_again" and res["runs"][k] != res["runs"][key(inj, "B*")]:
                raise SystemExit(f"two clean forks from step {inj} differ: no gap can be trusted")


def score(results, injects=INJECTS, doses=DOSES):
    """{rival: does RML undo beat it by the rule above}. Prints every cell."""
    seeds = [r["stamp"]["cfg"]["seed"] for r in results]
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"a seed appears twice: {seeds}")
    beats = {}
    for rival in ("B0", "ZClip"):
        ps = []
        for inj in injects:
            for c in doses:
                pairs = [(r["runs"][key(inj, rival, c)], r["runs"][key(inj, "RML_undo", c)]) for r in results]
                x = [sum(a["losses"]) - sum(b["losses"]) for a, b in pairs]
                held = [a["val"] - b["val"] for a, b in pairs]
                ok = all(map(math.isfinite, x))
                ps.append(sign_flip_p(x) if ok else 1.0)  # a diverged run can't support a win
                print(
                    f"vs {rival:>5} step {inj} c={c:g}: mean {sum(x) / len(x):+.4f}, RML better in "
                    f"{sum(v > 0 for v in x)} of {len(x)}, p={ps[-1]:.4f}{'' if ok else ' DIVERGED'}; "
                    f"held-out {sum(held) / len(held):+.5f}; per seed {[round(v, 4) for v in x]}"
                )
        beats[rival] = max(ps) <= 0.025
    print(f"seeds {seeds}; RML undo beats: {beats}")
    return beats


def main():
    from research.configs import load_config
    from research.harness.determinism import seed_everything

    ap = argparse.ArgumentParser()
    ap.add_argument("--score", nargs="+", metavar="JSON")
    for name in ("--cfg", "--data", "--out"):
        ap.add_argument(name)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    if a.score:
        results = []
        for path in a.score:
            with open(path) as f:
                results.append(json.load(f))
        score(results)
        return
    if None in (a.cfg, a.data, a.out, a.seed):
        ap.error("a run needs --cfg, --data, --seed and --out")
    cfg = load_config(a.cfg, {"seed": a.seed})
    seed_everything(a.seed, deterministic=True)
    res = {"stamp": _stamp(cfg), "trunks": {}, "runs": {}}
    if os.path.exists(a.out):
        with open(a.out) as f:
            old = json.load(f)
        if bad := _resume_mismatch(old["stamp"], res["stamp"]):
            raise SystemExit(f"{a.out} differs in {', '.join(bad)}: a resume would mix runs; use a new --out")
        res = old

    def save():
        with open(a.out + ".tmp", "w") as f:  # then rename: a kill mid-write can't truncate the results
            json.dump(res, f)
        os.replace(a.out + ".tmp", a.out)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save()  # a bad --out fails here, not after the trunk
    run(cfg, a.data, res, save)


if __name__ == "__main__":
    main()
