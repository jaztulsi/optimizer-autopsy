"""Natural-spike audit: does what the induced spikes showed hold on spikes a real run made by itself?

External validity for the induced-spike results, not a replacement for them: the causal claims stay on the
fork-and-replay proxy, where the spike, the clean twin and the gate are ours. GPU work: nothing here has run, and
nothing runs until the box is approved.

    (a) CATALOG, load_hf, bracket, locate: the released checkpoints that spiked, and the two around a spike.
    (b) replay_moments: Pythia and PolyPythias release weights only, so (m, v) at the pre-spike checkpoint s0 are
        rebuilt from K gradients at the frozen weights w(s0) on the K batches before s0. The dropped tail weighs b1^K
        in m and b2^K in v (b2 = 0.95, K = 100: 0.6%); the other error is how far w moved over those K steps.
        OPEN-1B releases its real (m, v), so rel_err scores the replay against them there.
    (c) date_state: Isochron Dating of the post-spike state. The clean twin and the rebuilt s0 are the controls: they
        must give no date, or MIN_EXCESS is wrong for this model (it was set on toy GPTs and the 11M proxy).
    (d) audit: from s0, train to the spike on the run's own batches, take the spike (spiked state) or skip it with
        the data cursor still moving (clean twin B*, OPEN-1B's own skip rule), then fork 300 steps from the spiked
        state: none, v_wipe, paired_shrink (v back to B*'s, m shrunk with it), clean_both (B*'s m and v). w stays
        spiked in every arm, so what an arm removes is the moments' share of the damage.

Blocking unknown for PolyPythias: a step-exact replay needs each seed's own batches (the seed changes batch
composition, 2503.09543 section 2). Whether those orders are public is not checked [UNV]. `batch_fn` is the caller's.
"""

import math

import torch

from research.autopsy.paired_shrink import FRESH_K, FRESH_SLOT, shrink
from research.harness.snapshot import capture, restore
from research.localizer import isochron

# PolyPythias (2503.09543 section 3) see loss spikes only in 410M seeds 3 and 4; the steps are in its App. A, Fig. 5,
# which was not read, so they stay None and `locate` finds them from the checkpoints. OPEN-1B: PLAN_V8 section 6
# and 8.2 (2609.17380, Table 7): two batches tripped its skip rule; DCP shards, read by load_open1b (tested on a toy
# DCP save; its key names match the real step_000001700 .metadata, whose tensors were never read). Steps count from 0
# as open-transformers' loop does (tag open-1b, src/pretrain/: train/loop.py:646-650, 992-993, 1067;
# train/checkpoint.py:285, 624; train/spike_protocol.py:85-92).
CATALOG = {
    "pythia-410m-seed3": {"hf": "EleutherAI/pythia-410m-seed3", "spike_steps": None},
    "pythia-410m-seed4": {"hf": "EleutherAI/pythia-410m-seed4", "spike_steps": None},
    "open-1b": {"hf": None, "spike_steps": (1781, 43736), "ckpt": "gs://gensyn-open-1b/ckpt", "every": 100},
}
# HF revisions of both repos above (their refs list, read 22 Dec 2026): step0, 1, 2, 4, ..., 512, then every 1000.
REVISIONS = (0, *(2**i for i in range(10)), *range(1000, 143_001, 1000))
# ponytail: Pythia-410M's settings as the Pythia paper gives them [UNV for PolyPythias: read each run's NeoX config
# before a GPU run]. One param group, so wd also hits biases and norms; split the groups if the config does.
PYTHIA_410M = {"lr": 3e-4, "betas": (0.9, 0.95), "eps": 1e-8, "wd": 0.01, "clip": 1.0}
# OPEN-1B: model card + open-transformers configs/train/1b_repop_v2.yaml (read 23 Dec 2026): peak 4.5e-4, warmup 667,
# cosine to 10% over 400B tokens; skips 5 steps when the grad norm passes 5 (from step 1000).
OPEN_1B = {"lr": 4.5e-4, "betas": (0.9, 0.95), "eps": 1e-8, "wd": 0.1, "clip": 1.0}
ARMS, GATE = ("none", "v_wipe", "paired_shrink", "clean_both"), 5  # GATE: steps of the two noop forks


def load_hf(repo, step, dtype=torch.float32):
    """One released checkpoint. transformers is not in CI or requirements.txt: install it on the GPU host only."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(repo, revision=f"step{step}", torch_dtype=dtype)


def load_open1b(path, names, model_key="model", optim_key="optim"):
    """One OPEN-1B checkpoint (a DCP folder: .metadata + .distcp shards) -> {"w", "m", "v", "adam_step"}, by name.

    Its moments are keyed by position (open-transformers docs/audit-replay-usage.md), so `names` is the model's
    parameter names in the optimizer's order. model_key and optim_key are [UNV]: list the top-level keys on the host.
    """
    import tempfile

    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

    with tempfile.TemporaryDirectory() as d:  # ponytail: loads the whole checkpoint into RAM (about 12 GB at 1B)
        dcp_to_torch_save(path, f"{d}/sd.pt")
        sd = torch.load(f"{d}/sd.pt", weights_only=True)
    state = {str(k): s for k, s in sd[optim_key]["state"].items()}
    ids = [str(i) for g in sd[optim_key]["param_groups"] for i in g["params"]]
    if len(ids) != len(names):
        raise ValueError(f"{len(names)} names for {len(ids)} optimizer params")
    snap = {"w": {n: sd[model_key][n].float() for n in names}, "adam_step": int(state[ids[0]]["step"])}
    for k, slot in (("m", "exp_avg"), ("v", "exp_avg_sq")):
        snap[k] = {n: state[i][slot].float() for n, i in zip(names, ids)}
    return snap


def bracket(step, revisions=REVISIONS):
    """(last checkpoint at or before `step`, first one after it)."""
    return max(r for r in revisions if r <= step), min(r for r in revisions if r > step)


def locate(losses):
    """{checkpoint step: loss on one fixed batch} -> the pair of neighbouring checkpoints with the largest rise."""
    s = sorted(losses)
    return max(zip(s, s[1:]), key=lambda p: losses[p[1]] - losses[p[0]])


def pythia_lr(step, peak=3e-4, total=143_000, warmup=1430, floor=0.1):
    """Warmup over 1%, then cosine to 10% of the peak [UNV: the NeoX scheduler's exact form]."""
    if step < warmup:
        return peak * step / warmup
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup))))


def hf_loss(model, x):
    return model(input_ids=x, labels=x).loss


def _params(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def _grads(model, micro, loss_fn, clip):
    """Mean loss over the micro-batches; leaves their mean gradient, clipped to `clip` (None: no clip), in .grad."""
    model.zero_grad(set_to_none=True)
    loss = 0.0
    for mb in micro:
        part = loss_fn(model, mb) / len(micro)
        part.backward()
        loss += float(part)
    ps = [p for _, p in _params(model)]
    return loss, float(torch.nn.utils.clip_grad_norm_(ps, clip if clip else math.inf))


def replay_moments(model, batches, b1, b2, loss_fn=hf_loss, clip=None):
    """(m, v) by name from the gradients of `batches` (oldest first, each a list of micro-batches) at the model's
    current weights, renormalised by the weight the K steps carry, so they estimate the long-run state."""
    m = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in _params(model)}
    v = {n: torch.zeros_like(t) for n, t in m.items()}
    for micro in batches:
        _grads(model, micro, loss_fn, clip)
        for n, p in _params(model):
            g = p.grad.float() if p.grad is not None else torch.zeros_like(m[n])
            m[n].mul_(b1).add_(g, alpha=1 - b1)
            v[n].mul_(b2).addcmul_(g, g, value=1 - b2)
    k = len(batches)
    return {n: t / (1 - b1**k) for n, t in m.items()}, {n: t / (1 - b2**k) for n, t in v.items()}


def rel_err(est, true):
    """sqrt(sum |est - true|^2 / sum |true|^2) over all tensors of two {name: tensor} dicts."""
    gap = sum(float((est[n].double() - true[n].double()).pow(2).sum()) for n in true)
    return (gap / sum(float(t.double().pow(2).sum()) for t in true.values())) ** 0.5


def make_opt(model, hp):
    return torch.optim.AdamW(
        [p for _, p in _params(model)], lr=hp["lr"] or 0.0, betas=hp["betas"], eps=hp["eps"], weight_decay=hp["wd"]
    )


def install(model, opt, m, v, step):
    """Write rebuilt moments into a fresh AdamW, with its step counter at `step` (bias correction ~1 there)."""
    for n, p in _params(model):
        opt.state[p] = {"step": torch.tensor(float(step)), "exp_avg": m[n].clone(), "exp_avg_sq": v[n].clone()}


def run(model, opt, batch_fn, start, n, hp, loss_fn, lr_at, apply=True, post_step=None):
    """n steps on the batches of steps start..start+n-1. apply=False computes them and skips the update (m, v and the
    step counter stay; the data cursor still moves). post_step(model) runs after every step, skipped or not (OPEN-1B's
    LSQ scale refresh). [(loss, pre-clip grad norm)]."""
    out = []
    for s in range(start, start + n):
        for g in opt.param_groups:
            g["lr"] = lr_at(s)
        out.append(_grads(model, batch_fn(s), loss_fn, hp["clip"]))
        if apply:
            opt.step()
        if post_step:
            post_step(model)
    return out


def date_state(model, opt, snap, batch_fn, loss_fn, k=FRESH_K):
    """Isochron's two excesses and its date for a snapshot. g2: mean squared gradient of k fresh batches (slots from
    FRESH_SLOT on, never trained on) at the snapshot's weights."""
    restore(model, opt, snap)
    b1, b2 = opt.param_groups[0]["betas"]
    g2 = 0.0
    for j in range(k):
        _grads(model, batch_fn(FRESH_SLOT + j), loss_fn, None)
        g2 += sum(float(p.grad.double().pow(2).sum()) for _, p in _params(model) if p.grad is not None) / k
    em = sum(float(t.double().pow(2).sum()) for t in snap["m"].values()) / (isochron.kappa(b1) * g2) - 1
    ev = sum(float(t.double().sum()) for t in snap["v"].values()) / g2 - 1
    return {"excess_m": em, "excess_v": ev, "age": isochron.date_from_excess(em, ev, b1, b2)}


def arm_state(name, post, clean):
    """The fork's start: the spiked snapshot with the arm's moment edit. B* is the clean twin itself."""
    if name == "B*":
        return clean
    if name == "none":
        return post
    if name == "v_wipe":
        return {**post, "v": {n: torch.zeros_like(t) for n, t in post["v"].items()}}
    if name == "clean_both":
        return {**post, "m": clean["m"], "v": clean["v"]}
    if name == "paired_shrink":
        m = {n: shrink(post["m"][n], post["v"][n], clean["v"][n])[0] for n in post["m"]}
        return {**post, "m": m, "v": clean["v"]}
    raise ValueError(name)


def audit(
    model,
    batch_fn,
    s0,
    spike,
    *,
    hp=PYTHIA_410M,
    k=100,
    steps=300,
    skip=1,
    loss_fn=hf_loss,
    lr_at=None,
    eval_fn=None,
    init=None,
    make_opt=make_opt,
    post_step=None,
):
    """The whole audit on a model loaded at checkpoint s0 < spike. batch_fn(step) -> list of micro-batches, the run's
    own batches for that step. `skip`: how many steps the clean twin skips from `spike` on (OPEN-1B skipped 5).
    `init`: a released state at s0 (load_open1b's dict); its w, m, v and step counter start the audit, and the K-step
    replay is only scored against it (rel_err, on AdamW's bias-corrected moments; k=0 skips the replay).
    make_opt(model, hp) and post_step(model) are the run's optimizer (its param groups) and per-step hook (see run).
    Returns dates, per-step losses of every arm and the extra loss summed over `steps` against B*."""
    lr_at = lr_at or (lambda s: hp["lr"])
    b1, b2 = hp["betas"]
    out = {"s0": s0, "spike": spike, "skip": skip, "k": k, "true_age": skip - 1}  # age 0: right after the spike
    if init:
        with torch.no_grad():
            for n, p in _params(model):
                p.copy_(init["w"][n])
    if k:
        m, v = replay_moments(model, [batch_fn(s) for s in range(s0 - k, s0)], b1, b2, loss_fn, hp["clip"])
    if init and k:
        t = init["adam_step"]
        out["replay_rel_err"] = {
            "m": rel_err(m, {n: x / (1 - b1**t) for n, x in init["m"].items()}),
            "v": rel_err(v, {n: x / (1 - b2**t) for n, x in init["v"].items()}),
        }
    opt = make_opt(model, hp)
    if init:
        install(model, opt, init["m"], init["v"], init["adam_step"])
    else:
        install(model, opt, m, v, s0)
    states = {"released_s0" if init else "rebuilt_s0": capture(model, opt, s0)}
    run(model, opt, batch_fn, s0, spike - s0, hp, loss_fn, lr_at, post_step=post_step)
    pre, t1 = capture(model, opt, spike), spike + skip
    out["spike_loss_gradnorm"] = run(model, opt, batch_fn, spike, skip, hp, loss_fn, lr_at, post_step=post_step)
    states["post"] = capture(model, opt, t1)
    restore(model, opt, pre)
    run(model, opt, batch_fn, spike, skip, hp, loss_fn, lr_at, apply=False, post_step=post_step)
    states["clean"] = capture(model, opt, t1)
    out["dates"] = {name: date_state(model, opt, s, batch_fn, loss_fn) for name, s in states.items()}

    def fork(snap, n):
        restore(model, opt, snap)
        losses = [x for x, _ in run(model, opt, batch_fn, t1, n, hp, loss_fn, lr_at, post_step=post_step)]
        return losses, (eval_fn(model) if eval_fn else None)

    a, b = fork(states["post"], GATE)[0], fork(states["post"], GATE)[0]
    if a != b:  # the Delta == 0 rule: two noop forks must match bit for bit
        raise RuntimeError(f"fork gate failed: {a} != {b}")
    out["gate_max_abs_delta"] = 0.0
    out["arms"] = {}
    for name in ("B*", *ARMS):
        losses, ev = fork(arm_state(name, states["post"], states["clean"]), steps)
        out["arms"][name] = {"losses": losses, "eval": ev}
    ref = out["arms"]["B*"]["losses"]
    for name in ARMS:
        r = out["arms"][name]
        r["extra_loss"] = sum(x - y for x, y in zip(r["losses"], ref))
        if eval_fn:
            r["extra_eval"] = r["eval"] - out["arms"]["B*"]["eval"]
    return out
