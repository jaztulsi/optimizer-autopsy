"""OPEN-1B natural-spike audit: external validity for the induced-spike results, not a replacement for them.

Nothing here has run. It is ready for the MI300X if a box is approved; it does not ask for one. GPU-hours: [estimate]
unknown until a step is timed on the host (1B params, 300-step forks x 5 arms + replay + gate per spike).

For each of OPEN-1B's two skip-rule spikes (steps 1781 and 43736, 0-based as their loop counts), it:
    1. finds the released checkpoints around the spike (every 100 steps: 1700/1800 and 43700/43800);
    2. loads the one before it with its real (m, v) (natural_spike.load_open1b) and scores a K-step replay against it;
    3. trains to the spike on the run's own batches, takes the 5 steps the run skipped (spiked state) or skips them
       with the data cursor moving (clean twin B*, the run's own rule), and dates all three states (Isochron Dating);
    4. forks 300 steps from the spiked state: none, v_wipe, paired_shrink, clean_both, against B* (natural_spike.audit).

The host supplies what is not public or not checked [UNV], as a module given by --host (research.gpu.open1b_host):
    model(device) -> the 1B model at any weights (the checkpoint's are loaded into it), dropout 0;
    batch_fn(step) -> list of micro-batches, the run's own batches for that step (loss_fn moves them to the device);
    loss_fn(model, micro_batch) -> scalar loss; TOKENS_PER_STEP (sets the cosine's length: 400B tokens);
    optional names(model) -> parameter names in the optimizer's order (default: named_parameters order),
    eval_fn(model) -> float, a held-out loss, and the run's own lr_at(step), make_opt(model, hp) and post_step(model)
    (defaults: natural_spike's cosine on steps, one AdamW group, nothing).

    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    python -m research.gpu.open1b_run --host research.gpu.open1b_host \\
        --ckpt '/data/open-1b/ckpt/step_{step:09d}/dcp' --out results/open1b
"""

import argparse
import importlib
import json
import os
import sys

from research.autopsy import natural_spike as ns

SKIP, WARMUP, FLOOR, TOKENS = 5, 667, 0.1, 400e9  # natural_spike.OPEN_1B's source; WARMUP in steps [UNV]


def checkpoints(spike, every=ns.CATALOG["open-1b"]["every"]):
    """The released checkpoints around a spike: (last at or before it, first after it)."""
    return ns.bracket(spike, range(0, spike + 2 * every, every))


def run_spike(host, spike, ckpt, *, steps=300, k=100, every=ns.CATALOG["open-1b"]["every"], device="cpu"):
    s0, s1 = checkpoints(spike, every)
    model = host.model(device)
    names = host.names(model) if hasattr(host, "names") else [n for n, _ in ns._params(model)]
    total = TOKENS / host.TOKENS_PER_STEP
    out = ns.audit(
        model,
        host.batch_fn,
        s0,
        spike,
        hp=ns.OPEN_1B,
        k=k,
        steps=steps,
        skip=SKIP,
        loss_fn=host.loss_fn,
        lr_at=getattr(host, "lr_at", None) or (lambda s: ns.pythia_lr(s, ns.OPEN_1B["lr"], total, WARMUP, FLOOR)),
        eval_fn=getattr(host, "eval_fn", None),
        init=ns.load_open1b(ckpt.format(step=s0), names),
        make_opt=getattr(host, "make_opt", ns.make_opt),
        post_step=getattr(host, "post_step", None),
    )
    return {**out, "checkpoints": [s0, s1], "ckpt": ckpt.format(step=s0)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", required=True, help="module with model, batch_fn, loss_fn, TOKENS_PER_STEP")
    p.add_argument("--ckpt", required=True, help="DCP folder with {step}, e.g. /data/ckpt/step_{step:09d}/dcp")
    p.add_argument("--out", required=True)
    p.add_argument("--spike", type=int, nargs="*", default=list(ns.CATALOG["open-1b"]["spike_steps"]))
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--k", type=int, default=100)
    a = p.parse_args(argv)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise SystemExit("export CUBLAS_WORKSPACE_CONFIG=:4096:8 before python starts")
    from research.harness.determinism import seed_everything

    seed_everything(0)  # before the host builds the model on the GPU
    host = importlib.import_module(a.host)
    os.makedirs(a.out, exist_ok=True)
    for spike in a.spike:
        res = run_spike(host, spike, a.ckpt, steps=a.steps, k=a.k, device="cuda")
        with open(os.path.join(a.out, f"spike_{spike}.json"), "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
