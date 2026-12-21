"""Rebuild a prereg-v3 instance's trunk and read its results, so new arms run without repeating the old ones.

The v3 run kept no snapshots, so the trunk is replayed (seeded, deterministic). `check_replay` then demands that a
fork's step losses equal the stored ones bit for bit; that only holds on the box and container v3 ran on.
"""

import glob
import json
import os

from research.autopsy import undo
from research.autopsy.probes import spike_delta
from research.harness.fork import prime_trunk, run_fork
from research.spikes.induce import induce


def load_ref(instance_dir: str) -> tuple:
    """(result json, inject step, trunk seed) of one instance dir such as ckpt/prereg_v3/s1_inj1000."""
    (path,) = glob.glob(os.path.join(instance_dir, "*_core.json"))
    with open(path) as f:
        ref = json.load(f)
    name = os.path.basename(path)
    return ref, int(name.split("_inj")[1].split("_")[0]), int(name.split("_seed")[1].split("_")[0])


def check_replay(ref: dict, name: str, losses: list) -> None:
    want = ref["branches"][name]["train_losses"][: len(losses)]
    if losses != want:
        raise SystemExit(f"{name} does not replay the v3 run: {losses[:4]} != {want[:4]}; new arms can't be compared")


def spike_deltas(cfg, data_dir, snap, device) -> dict:
    """G, the planted arms' direction: what the corrupt batch at the fork step adds to the clean gradient."""
    s, log = snap["step"], undo.new_log()
    spike = induce("corrupt_batch", cfg, s, 1).pre_step
    record = undo.as_record_hook(log, [s], data_dir=data_dir)
    run_fork(cfg, data_dir, snap, steps=1, device=device, seed=False, pre_step=spike, pre_opt_step=record)
    return spike_delta(log, s)


def setup(config: str, instance_dir: str, data_dir: str, *, first: bool, device: str) -> tuple:
    """(ref, cfg, snapshot at the inject step). `first`: this process has not touched CUDA yet."""
    from research.configs import load_config

    ref, inject, seed = load_ref(instance_dir)
    cfg = load_config(config)
    cfg["seed"] = seed
    b1b2 = os.path.basename(glob.glob(os.path.join(instance_dir, "*_core.json"))[0]).split("_b")[-1]
    cfg["optim"]["betas"] = [float(b) for b in b1b2.removesuffix("_core.json").split("-")]
    return ref, cfg, prime_trunk(cfg, data_dir, inject, device=device, deterministic=first)


def preflight() -> None:
    """In a child process: check_env touches the GPU, and seeding must come before any CUDA work."""
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", "from research.harness.preflight import check_env; check_env()"], check=True)
