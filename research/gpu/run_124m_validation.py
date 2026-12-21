"""Runner B: the 124M validation block on the AMD MI300X (ROCm). Start it with run_124m_validation.sh.

Exploratory: no tagged pre-registration covers 124M. Every number comes from forks on one box: never pool it with
Kaggle (CUDA) or prereg-v3 (11M) results.

    --gate              prime 10 steps; two noop forks of 5 steps must match bit for bit (max|d| = 0). No tolerance
                        is registered, so any difference stops the block. Times a step and projects the GPU-hours.
    --seed S --tier T   one seed's arms of one tier. One process per seed: seeding must be its first CUDA touch.
    --summarize         damage tables, the protective-v test, wipe-v, B2 and the isochron calibration.

One spike step at INJECT; every arm is read h steps after it on the held-out val slots. Conditions:
    a   the corrupt batch, clip 1.0 (the realistic spike)
    b   the same with the clip off in the fork only (the trunk kept it), for B* too
    c   30 x the corrupt batch's clipped extra gradient, planted after the clip, on the clean stream
Arms: swap_X = the spiked state with the clean twin's X in {w, m, v} copied in at INJECT + 1 (the 2^3 split: B0 is
swap of nothing, B* of all three; swap_v and swap_mv are exact undo-v and undo-m+v, the protective-v test). Bvreset
wipes v there. Paired@0 undoes v's share and shrinks m with v (Spec 1). Bzclip and Bspam run their hooks through the
spike. Tiers, so a short budget still answers the main questions first: 1 = a's core and B2, 2 = c's, 3 = b's core,
4 = the other hybrids. Isochron rows (excess of m^2 and v at ages 0..16) ride on a|B*, a|B0 and c|B0.
"""

import argparse
import copy
import json
import math
import os
import sys
import time

ENV = os.environ.get
INJECT, HORIZON, ACCUM = int(ENV("OA_INJECT", 300)), int(ENV("OA_HORIZON", 100)), int(ENV("OA_ACCUM", 8))
HOURS, WARMUP, DOSE, PROBES = float(ENV("OA_HOURS", 5)), 100, 30.0, 8
HS, AGES = sorted({1, 10, 50, HORIZON}), (0, 1, 2, 4, 8, 16)
OUT, CK = ENV("OA_OUT", "results/mi300x_124m_validation"), ENV("OA_CKPT", "")
DATA = os.path.join(CK, "data", "llm124m_100m")
CORE = ["B0", "swap_v", "swap_mv", "Bvreset"]
B2 = ["Paired@0", "Bzclip", "Bspam"]
TIERS = {
    1: [f"a|{n}" for n in ["B*", *CORE, *B2]],
    2: [f"c|{n}" for n in CORE + B2],
    3: [f"b|{n}" for n in ["B*", *CORE]],
    4: [f"{c}|swap_{x}" for c in "acb" for x in ("w", "m", "wm", "wv")],
}
REF = {"a": "a|B*", "b": "b|B*", "c": "a|B*"}  # c's clean twin is a's: same trunk, same clean stream
ISO = {"a|B*", "a|B0", "c|B0"}


def config(seed):
    from research.configs import load_config

    cfg = load_config("research/experiments/llm124m/config.yaml")
    cfg["seed"] = seed
    cfg["train"].update(grad_accum=ACCUM, max_steps=INJECT + HORIZON + 1)
    cfg["optim"]["schedule"] = {"kind": "wsd", "warmup": WARMUP, "decay": 0}  # warmup, then flat at 6e-4
    cfg["data"]["dir"] = DATA
    return cfg


def clip_off(cfg):
    out = copy.deepcopy(cfg)
    out["optim"]["grad_clip"] = 0.0
    return out


def write(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


class Clock:
    """GPU wall-seconds spent by every process of the block, kept in OUT/spent.json across sessions."""

    def __init__(self):
        self.path, self.last = os.path.join(OUT, "spent.json"), time.time()

    def spent(self):
        return json.load(open(self.path))["seconds"] if os.path.exists(self.path) else 0.0

    def tick(self):
        now = time.time()
        write(self.path, {"seconds": self.spent() + now - self.last, "cap_hours": HOURS})
        self.last = now

    def over(self):
        return self.spent() > HOURS * 3600


def gate(clock):
    import torch

    from research.harness.fork import fork_determinism_gate, prime_trunk

    path = os.path.join(OUT, "gate.json")
    if os.path.exists(path) and json.load(open(path))["PASS"]:
        return 0
    cfg = config(0)
    snap = prime_trunk(cfg, DATA, 10, device="cuda", deterministic=True)
    t = time.time()
    try:
        d, err = fork_determinism_gate(cfg, DATA, snap, 5, device="cuda", seed=False), None
    except AssertionError as e:
        d, err = None, str(e)
    sec = (time.time() - t) / 10
    arms = sum(len(v) for v in TIERS.values())
    per_seed = INJECT + arms * (HORIZON + 1) + 3 + len(ISO) * len(AGES) * PROBES  # ponytail: a probe ~ one step
    out = {
        "PASS": d == 0.0,
        "max_delta": d,
        "error": err,
        "device": torch.cuda.get_device_name(0),
        "hip": torch.version.hip,
        "s_per_step": sec,
        "projected_gpu_hours_5_seeds": 5 * per_seed * sec / 3600,
        "cap_hours": HOURS,
    }
    write(path, out)
    clock.tick()
    print(json.dumps(out, indent=1))
    return 0 if out["PASS"] else 1


class Seed:
    def __init__(self, seed, clock):
        import torch

        from research.analysis.eval import heldout_steps
        from research.harness import snapshot
        from research.harness.determinism import seed_everything
        from research.harness.fork import prime_trunk
        from research.spikes.induce import induce

        self.seed, self.clock, self.torch = seed, clock, torch
        self.cfg = config(seed)
        self.recipe = induce("corrupt_batch", self.cfg, INJECT, 1)
        self.val = heldout_steps(DATA, self.cfg["train"]["batch_size"], self.cfg["model"]["block_size"])
        self.cache = {}
        path = os.path.join(CK, f"seed{seed}_trunk.safetensors")
        if os.path.exists(path):
            seed_everything(seed, deterministic=True)
            self.trunk = snapshot.load(path)
        else:
            self.trunk = prime_trunk(self.cfg, DATA, INJECT, device="cuda", deterministic=True)
            snapshot.save(self.trunk, path + ".tmp")
            os.replace(path + ".tmp", path)
            clock.tick()

    def cfg_for(self, cond):
        return clip_off(self.cfg) if cond == "b" else self.cfg

    def fork(self, cfg, snap, steps, rows=None, cond_arm=None, **hooks):
        """Run one fork; returns (step losses, {h: held-out loss}), and appends isochron rows if `rows` is given."""
        from research.analysis.eval import horizon_probe
        from research.harness.fork import run_fork

        val = {}
        probe = horizon_probe(DATA, self.val, cfg["train"]["batch_size"], [INJECT + h for h in HS], val)
        on_step, intervention = probe, None
        if rows is not None:
            iso = self.iso_hook(cfg, cond_arm, rows)

            def intervention(model, opt):  # at fork start: the state right after the spike step
                iso(model, opt, 0)

            def on_step(step, info):
                probe(step, info)
                if step - INJECT in AGES and step > INJECT:
                    iso(info["model"], info["opt"], step - INJECT)

        kw = dict(steps=steps, device="cuda", on_step=on_step, seed=False, **hooks)
        losses = run_fork(cfg, DATA, snap, intervention, **kw)
        return losses, {str(h): val.get(INJECT + h, math.nan) for h in HS}

    def iso_hook(self, cfg, cond_arm, rows):
        from research.autopsy import undo
        from research.localizer import isochron

        b1 = cfg["optim"]["betas"][0]

        def at(model, opt, age):
            torch = self.torch
            named = [(n, p) for n, p in model.named_parameters() if p in opt.state]
            g2 = None
            for k in range(PROBES):
                g = undo.clean_final_grads(model, cfg, DATA, 10**6 + k)
                g2 = {n: g[n] ** 2 / PROBES + (0 if g2 is None else g2[n]) for n, _ in named}
            m, v, s = (torch.cat([t.double().flatten() for t in ts]) for ts in zip(*(
                (opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"], g2[n]) for n, p in named)))  # fmt: skip
            em, ev = isochron.excess(m, v, s, b1)
            rows.append({"arm": cond_arm, "age": age, "em": em, "ev": ev})

        return at

    def states(self, cond):
        """(clean twin, spiked state, record log) at step INJECT + 1, from 1-step forks of the trunk; cached."""
        if cond in self.cache:
            return self.cache[cond]
        if cond == "c":
            self.cache["c"] = self.states("a")[0], *self.spiked_c()
            return self.cache["c"]
        from research.autopsy import undo
        from research.harness.fork import run_fork
        from research.harness.snapshot import capture

        cfg, got, log = self.cfg_for(cond), {}, undo.new_log()

        def grab(key):
            return lambda step, info: got.__setitem__(key, capture(info["model"], info["opt"], INJECT + 1))

        run_fork(cfg, DATA, self.trunk, steps=1, device="cuda", on_step=grab("clean"), seed=False)
        record = undo.as_record_hook(log, [INJECT], data_dir=DATA)
        run_fork(cfg, DATA, self.trunk, steps=1, device="cuda", on_step=grab("spiked"), seed=False,
                 pre_step=self.recipe.pre_step, pre_opt_step=record)  # fmt: skip
        self.cache[cond] = got["clean"], got["spiked"], log
        return self.cache[cond]

    def plant_hooks(self):
        from research.autopsy.probes import plant, planted_clean_fn, spike_delta

        G = spike_delta(self.states("a")[2], INJECT)  # what the corrupt batch added to the clipped clean gradient
        return plant(G, {INJECT: DOSE}), planted_clean_fn(G, {INJECT: DOSE})

    def spiked_c(self):
        from research.autopsy import undo
        from research.autopsy.probes import chain_opt
        from research.harness.fork import run_fork
        from research.harness.snapshot import capture

        add, clean_fn = self.plant_hooks()
        got, log = {}, undo.new_log()
        hook = chain_opt(add, undo.as_record_hook(log, [INJECT], clean_fn=clean_fn))

        def grab(step, info):
            got["s"] = capture(info["model"], info["opt"], INJECT + 1)

        run_fork(self.cfg, DATA, self.trunk, steps=1, device="cuda", seed=False, pre_opt_step=hook, on_step=grab)
        return got["s"], log

    def run(self, arm, res):
        from research.autopsy import paired_shrink
        from research.autopsy.probes import chain_opt
        from research.baselines import reset
        from research.harness.fork import make_baseline_branches

        cond, name = arm.split("|")
        cfg, rows, hooks, t = self.cfg_for(cond), ([] if arm in ISO else None), {}, time.time()
        if name in ("Bzclip", "Bspam"):  # from the trunk, so the hook sees the spike; a fresh primed hook per arm
            br = make_baseline_branches(cfg, self.recipe, device="cuda", **self.trunk["meta"]["baseline_priming"])
            b, snap, steps = br[name], self.trunk, HORIZON + 1
            cfg = b.cfg
            if cond == "c":  # planted before the hook, so the hook sees the dose; no corrupt batch
                hooks["pre_opt_step"] = chain_opt(self.plant_hooks()[0], b.pre_opt_step)
            else:
                hooks.update(pre_step=b.pre_step, pre_opt_step=b.pre_opt_step)
        else:
            clean, spiked, log = self.states(cond)
            steps, snap = HORIZON, spiked
            if name == "B*":
                snap = clean
            elif name.startswith("swap_"):
                snap = {**spiked, **{k: clean[k] for k in name[5:]}}
            elif name == "Bvreset":
                hooks["pre_step"] = reset.as_pre_step(INJECT + 1, reset.V_ONLY)
            elif name == "Paired@0":
                res["paired"][arm] = {}
                hooks["pre_step"] = paired_shrink.repair(log, INJECT + 1, "paired", res["paired"][arm])
        losses, val = self.fork(cfg, snap, steps, rows, arm, **hooks)
        res["arms"][arm] = {"val": val, "train_losses": losses, "seconds": time.time() - t}
        res["iso"] += rows or []


def run_seed(seed, tier, clock):
    path = os.path.join(OUT, f"seed{seed}.json")
    res = json.load(open(path)) if os.path.exists(path) else {"seed": seed, "arms": {}, "iso": [], "paired": {}}
    res.update(inject=INJECT, horizon=HORIZON, grad_accum=ACCUM, horizons=HS, ages=list(AGES), dose=DOSE)
    res["betas"] = config(seed)["optim"]["betas"]
    todo = [a for a in TIERS[tier] if a not in res["arms"]]
    if not todo:
        return 0
    if clock.over():
        return 3
    try:
        s = Seed(seed, clock)
    finally:
        clock.tick()
    for arm in todo:
        if clock.over():
            return 3  # ponytail: checked between arms, so the cap can overshoot by one arm (~HORIZON steps)
        print(f"seed {seed} {arm} start {time.strftime('%H:%M:%S')}", flush=True)
        try:
            s.run(arm, res)
            write(path, res)
        finally:
            clock.tick()  # a crashed arm still spent its GPU time
    return 0


def summarize():
    from research.localizer import isochron

    seeds = []
    for f in sorted(os.listdir(OUT)):
        if f.startswith("seed") and f.endswith(".json"):
            seeds.append(json.load(open(os.path.join(OUT, f))))
    if not seeds:
        return
    hs = [str(h) for h in seeds[0]["horizons"]]
    end = hs[-1]

    def damage(r, arm, h=end):
        ref = r["arms"].get(REF[arm[0]])
        return r["arms"][arm]["val"][h] - ref["val"][h] if ref and arm in r["arms"] else math.nan

    def stat(xs):
        xs = [x for x in xs if math.isfinite(x)]
        n = len(xs)
        mean = sum(xs) / n if n else math.nan
        sd = (sum((x - mean) ** 2 for x in xs) / (n - 1)) ** 0.5 if n > 1 else math.nan
        return {"mean": mean, "sd": sd, "n": n}

    arms = sorted({a for r in seeds for a in r["arms"]})
    out = {"note": "exploratory, 124M, MI300X only; damage = held-out loss minus the clean twin's at h steps after"}
    out["damage"] = {a: {h: {**stat([damage(r, a, h) for r in seeds]), "by_seed": {r["seed"]: damage(r, a, h)
                     for r in seeds}} for h in hs} for a in arms}  # fmt: skip
    vs_none = {}  # each arm minus B0, paired by seed, at the last horizon: < 0 means better than doing nothing
    for a in arms:
        c = a[0]
        if a not in (f"{c}|B0", REF[c]):
            d = [damage(r, a) - damage(r, f"{c}|B0") for r in seeds]
            vs_none[a] = {**stat(d), "seeds_worse_than_B0": sum(x > 0 for x in d if math.isfinite(x))}
    out["vs_B0_at_end"] = vs_none
    out["protective_v"] = {c: {k: vs_none.get(f"{c}|{k}") for k in ("swap_v", "swap_mv", "Bvreset")} for c in "abc"}

    b1, b2 = seeds[0].get("betas", [0.9, 0.95])
    rows = [dict(row, seed=r["seed"]) for r in seeds for row in r["iso"]]
    calib = [min(x["em"], x["ev"]) for x in rows if x["arm"] == "a|B*" and x["seed"] in (1, 2)]
    if calib:
        T = max(0.0, max(calib))  # the largest clean excess on seeds 1 and 2: no false date there by construction
        test = [x for x in rows if x["seed"] not in (1, 2)]

        def dated(x):
            return isochron.date_from_excess(x["em"], x["ev"], b1, b2, T)

        clean = [x for x in test if x["arm"] == "a|B*"]
        iso = {"T": T, "calibration_rows": len(calib), "false_date_rate": stat([float(not math.isnan(dated(x)))
               for x in clean]), "spiked": {}}  # fmt: skip
        for a in ("a|B0", "c|B0"):
            sp = [x for x in test if x["arm"] == a]
            iso["spiked"][a] = {
                "detected": stat([float(not math.isnan(dated(x))) for x in sp]),
                "abs_age_error": stat([abs(dated(x) - x["age"]) for x in sp]),
                "by_age": {g: stat([dated(x) for x in sp if x["age"] == g]) for g in seeds[0]["ages"]},
            }
        out["isochron"] = iso
    write(os.path.join(OUT, "summary.json"), out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gate", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--seed", type=int)
    p.add_argument("--tier", type=int, choices=sorted(TIERS))
    a = p.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    if a.summarize:
        return summarize()
    if not CK:
        raise SystemExit("set OA_CKPT to a folder outside the repo (trunk snapshots, about 1.5 GB a seed)")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise SystemExit("export CUBLAS_WORKSPACE_CONFIG=:4096:8 before python starts (run_124m_validation.sh does)")
    clock = Clock()
    if a.gate:
        return gate(clock)
    if a.seed is None or a.tier is None:
        p.error("--seed and --tier, or --gate, or --summarize")
    return run_seed(a.seed, a.tier, clock)


if __name__ == "__main__":
    sys.exit(main())
