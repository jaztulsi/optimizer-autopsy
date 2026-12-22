"""Spec 1, paired shrink kill test (docs/research/cycle_1_specs.md): does shrinking m with v remove undo-v's harm?

    python -m research.autopsy.paired_shrink --config results/mi300x_2026-10-27/t1_pilot/config.yaml \
        --data-dir $DATA --instance $PREREG/s1_inj1000 --instance $PREREG/s1_inj1800 --out results/paired_shrink

Reading of the spec: seed 1 of prereg-v3 instead of seed 0, so that B*, none, undo-v and undo-m+v are read from the v3
results and not run again. Only the two new arms (paired, projection) run in full; none and undo-v run 5 steps, to
prove the replay is bitwise and to log the size of their first repaired step.
"""

import argparse
import json
import math
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from research.analysis.eval import horizon_probe  # noqa: E402
from research.autopsy import from_prereg, undo  # noqa: E402
from research.autopsy.probes import chain_opt, plant, planted_clean_fn  # noqa: E402
from research.harness.fork import compose, run_fork  # noqa: E402
from research.localizer import isochron  # noqa: E402

DOSES, C_PROJ, MARGIN, SHORT = (10, 30), 1.165, 0.005, 5
FRESH_SLOT, FRESH_K, POLE_GAP = 10**6, 20, 2.0  # log-free targets: docs/research/spec_logfree_paired_shrink.md


def shrink(m, v_before, v_after):
    """Arm 4: (s * m, s) with s = min(1, sqrt(v_after / v_before)); v_after = 0 clears m, else v_before = 0 keeps it."""
    s = torch.where(v_before > 0, (v_after / v_before).sqrt().clamp(max=1), torch.ones_like(v_before))
    s = torch.where(v_after > 0, s, torch.zeros_like(s))  # wins when both are 0, so no 0/0 survives
    return s * m, s


def project(m, v_after):
    """Arm 5: |m| <= C sqrt(v_after)."""
    bound = C_PROJ * v_after.sqrt()
    return torch.maximum(torch.minimum(m, bound), -bound)


def fresh_g2(model, cfg, data_dir, k=FRESH_K) -> dict:
    """{name: mean squared gradient} of k fixed train slots from FRESH_SLOT on (head_to_head.py's dating slots), far
    past any run's last step. The fork's own batches, data cursor and grads stay as they were (B*'s rule)."""
    g2 = {}
    for j in range(k):
        for n, g in undo.clean_final_grads(model, cfg, data_dir, FRESH_SLOT + j).items():
            g2[n] = g2.get(n, 0) + g.double() ** 2 / k
    return g2


def date(ms, vs, g2s, b1, b2) -> float:
    """`isochron.date` of the whole model, summed tensor by tensor (no concatenated copy). NaN: nothing to date."""
    s = sum(float(g.sum()) for g in g2s)
    em = sum(float(m.double().pow(2).sum()) for m in ms) / (isochron.kappa(b1) * s) - 1
    ev = sum(float(v.double().sum()) for v in vs) / s - 1
    return isochron.date_from_excess(em, ev, b1, b2)


def target_v(target, m, v, g2, age, b1, b2):
    """One tensor's log-free v level. "shock_null": `isochron.shock_null` at `age`. "fresh": g2, except that v stays
    where g2 = 0 (no fresh batch reached the coordinate, e.g. a rare token's embedding row: no evidence)."""
    if target == "fresh":
        return torch.where(g2 > 0, g2, v.double()).to(v.dtype)
    return isochron.shock_null(m.double(), v.double(), age, b1, b2).to(v.dtype)


def _set_target(ctx, named, target, data_dir, age, stats) -> bool:
    """Write the log-free target into v in place. Without `age`, Isochron dates the state first: a NaN date, or a
    shock-null date within POLE_GAP of the blind age, writes nothing and returns False."""
    opt = ctx["opt"]
    b1, b2 = opt.param_groups[0]["betas"]
    g2 = fresh_g2(ctx["model"], ctx["cfg"], data_dir)
    st = [opt.state[p] for _, p in named]
    if age is None:
        age = stats["date"] = date([s["exp_avg"] for s in st], [s["exp_avg_sq"] for s in st], g2.values(), b1, b2)
        near_pole = target == "shock_null" and abs(age - isochron.blind_age(b1, b2)) < POLE_GAP
        if math.isnan(age) or near_pole:
            stats["refused"] = True
            return False
    zero = unseen = total = 0
    with torch.no_grad():
        for (n, _), s in zip(named, st):
            new = target_v(target, s["exp_avg"], s["exp_avg_sq"], g2[n], age, b1, b2)
            zero, unseen, total = zero + int((new == 0).sum()), unseen + int((g2[n] == 0).sum()), total + new.numel()
            s["exp_avg_sq"].copy_(new)
    stats.update(refused=False, v_target_0=zero / total, g2_0=unseen / total)
    return True


def repair(log, at, kind, stats, target="log", data_dir=None, age=None):
    """`pre_step`: at step `at`, set v to the target, then edit m ("v": not at all). target "log" undoes v exactly as
    arm 2 does. "shock_null" and "fresh" need no log (spec_logfree_paired_shrink.md, Option B) but need `data_dir`;
    `age` skips the dating (the true-age arm, which separates dating error from target error)."""

    def pre_step(step, ctx):
        if step != at:
            return
        model, opt = ctx["model"], ctx["opt"]
        named = [(n, p) for n, p in model.named_parameters() if p in opt.state]
        before = {n: opt.state[p]["exp_avg_sq"].clone() for n, p in named}
        if target == "log":
            undo.undo(model, opt, log, at, "v")
        elif not _set_target(ctx, named, target, data_dir, age, stats):
            return
        if kind == "v":
            return
        counts, total = dict.fromkeys(("v_fell", "v_rose", "v_after_0", "v_before_0"), 0), 0
        with torch.no_grad():
            for n, p in named:
                m, v, old = opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"], before[n]
                for key, hit in zip(counts, (v < old, v > old, v == 0, old == 0)):
                    counts[key] += int(hit.sum())
                total += m.numel()
                if kind == "paired":
                    new, s = shrink(m, old, v)
                    q = torch.quantile(s.flatten()[:: max(1, s.numel() // 1_000_000)].float(), torch.tensor(
                        [0.1, 0.5, 0.9], device=s.device))  # fmt: skip
                    stats.setdefault("s_quantiles", {})[n] = q.tolist()
                else:
                    new = project(m, v)
                m.copy_(new)
        stats.update({k: c / total for k, c in counts.items()})

    return pre_step


def first_update(at, out):
    """`on_step` logging the norm of the weight update of step `at`."""
    last = {}

    def on_step(step, info):
        if step == at - 1:
            last.update({n: p.detach().clone() for n, p in info["model"].named_parameters()})
        elif step == at:
            gap = sum(float((p.detach() - last[n]).double().pow(2).sum()) for n, p in info["model"].named_parameters())
            out["update_norm"] = gap**0.5

    return on_step


def run(cfg, data_dir, snap, ref, *, device, doses=DOSES) -> dict:
    s, at = snap["step"], snap["step"] + 1  # lag 0
    steps = cfg["train"]["max_steps"] - s
    batch = cfg["train"]["batch_size"]
    delta = from_prereg.spike_deltas(cfg, data_dir, snap, device)
    out = {}
    for c in doses:
        px = f"Px{c:g}"
        for name, ref_name, kind, n in (
            ("none", px, None, SHORT),
            ("undo_v", f"{px}|U_v@0", "v", SHORT),
            ("paired", None, "paired", steps),
            ("project", None, "project", steps),
        ):
            stats, vals, log = {}, {}, undo.new_log()
            record = undo.as_record_hook(log, [s], clean_fn=planted_clean_fn(delta, {s: c}))
            hooks = [first_update(at, stats)]
            if n == steps:
                hooks.append(horizon_probe(data_dir, ref["val_slots"], batch, ref["horizons"], vals))
            losses = run_fork(
                cfg, data_dir, snap, steps=n, device=device, seed=False,
                pre_step=repair(log, at, kind, stats) if kind else None,
                pre_opt_step=chain_opt(plant(delta, {s: c}), record), on_step=compose(*hooks),
            )  # fmt: skip
            if ref_name:
                from_prereg.check_replay(ref, ref_name, losses)
            else:  # before the repair's first effect on a loss, a new arm is the planted run
                from_prereg.check_replay(ref, px, losses[:2])
            clean = ref["branches"]["B*"]["val"]
            out[f"{px}|{name}"] = {
                "losses": losses,
                "damage": {h: x - clean[str(h)] for h, x in vals.items()},
                **stats,
            }
        end = str(max(ref["horizons"]))
        clean = ref["branches"]["B*"]["val"][end]
        none, undo_v, undo_mv = (
            ref["branches"][a]["val"][end] - clean for a in (px, f"{px}|U_v@0", f"{px}|U_mv@0")
        )
        paired = out[f"{px}|paired"]["damage"][max(ref["horizons"])]
        out[f"{px}|summary"] = {
            "none": none, "undo_v": undo_v, "undo_mv": undo_mv, "paired": paired,
            "project": out[f"{px}|project"]["damage"][max(ref["horizons"])],
            "harm": undo_v - none,
            "removed_share": (undo_v - paired) / (undo_v - none) if undo_v > none else None,
        }  # fmt: skip
        print(s, px, out[f"{px}|summary"], flush=True)
    return out


def verdict(summaries: list) -> str:
    """The spec's rule over the c = 30 cells of both inject steps. A diverged paired arm fails."""
    if any(x["removed_share"] is None for x in summaries):
        return "inconclusive: undo-v does no harm in a cell"
    if any(not (math.isfinite(x["paired"]) and x["removed_share"] >= 0.5) for x in summaries):
        return "falsified"
    return "pass" if all(x["paired"] <= x["none"] + MARGIN for x in summaries) else "inconclusive"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Spec 1, paired shrink kill test")
    for flag in ("--config", "--data-dir"):
        ap.add_argument(flag, required=True)
    ap.add_argument("--instance", action="append", required=True, help="a prereg-v3 dose instance dir; repeat")
    ap.add_argument("--out", default="results/paired_shrink")
    a = ap.parse_args(argv)
    from_prereg.preflight()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for i, inst in enumerate(a.instance):
        ref, cfg, snap = from_prereg.setup(a.config, inst, a.data_dir, first=i == 0, device=device)
        res[os.path.basename(inst.rstrip("/"))] = run(cfg, a.data_dir, snap, ref, device=device)
        cells = [r["Px30|summary"] for r in res.values() if "Px30|summary" in r]
        res_all = {"instances": res, "verdict": verdict(cells) if len(cells) >= 2 else "needs both inject steps"}
        with open(os.path.join(a.out, "paired_shrink.json"), "w") as f:
            json.dump(res_all, f, indent=1)
    print(res_all["verdict"])


if __name__ == "__main__":
    main()
