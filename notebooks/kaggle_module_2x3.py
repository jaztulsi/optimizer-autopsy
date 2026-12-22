"""Module-level 2^3 moment factorial (docs/research/spec_module_2x3.md) on free Kaggle GPUs. Never run it on a laptop.

Kaggle: Accelerator "GPU T4 x2", Internet on. Paste this file into one code cell, then Save Version -> Save & Run All.
It writes /kaggle/working/kaggle_module_2x3_results.zip after every job; to resume after a timeout, add that output as
an input and run again. Seeds 1-7, spike at step 1000: one factorial job per seed (c = 30), then one echo job per seed
(ride-along (a): X4's none arm, z = 30 to 30000, 60 steps; score it by the spec's D_eff rule, not by the JSON's own X4
verdict). An echo job reuses its seed's factorial snapshot; in a resumed session without one it trains the trunk again.

Everything but the jobs and the gate records is Runner A's (notebooks/kaggle_11m_final_batch.py): the config, the noop
gate that stops the batch on a nonzero delta, the job queue and the zip. These are CUDA numbers: never pool them with
MI300X results.

THE GATE. No 2^3 result counts unless the T4 Delta == 0 gate passed at the start of the batch that produced it. Every
session runs the gate again (Runner A alone would accept a restored PASS from an earlier machine) and keeps it as
gates/<session>.json; each job's folder names its session in session_gate.json. THE ANALYSIS MUST REFUSE to score a
seed whose job has no session_gate.json, or whose named gates/<session>.json is missing or not PASS.
"""

import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

REPO = "https://github.com/jaztulsi/optimizer-autopsy.git"
BRANCH = os.environ.get("OA_BRANCH", "main")
SRC = "/tmp/oa/repo"  # Runner A's SRC, so it does not clone again
NAME = "kaggle_module_2x3_results"


def load_runner_a(path):
    spec = importlib.util.spec_from_file_location("runner_a", path)
    a = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a)
    a.BRANCH = BRANCH
    a.RES, a.ZIP = f"{a.WORK}/{NAME}", f"{a.WORK}/{NAME}.zip"
    session = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.urandom(3).hex()}"
    runner_a_gate = a.gate

    def gate(n):
        """Runner A's gate, run afresh: its early return on a restored PASS would skip this machine."""
        g = f"{a.RES}/gate"
        shutil.rmtree(g, ignore_errors=True)
        try:
            runner_a_gate(n)
        finally:  # a failed gate is kept too
            if os.path.exists(f"{g}/summary.json"):
                os.makedirs(f"{a.RES}/gates", exist_ok=True)
                shutil.copy(f"{g}/summary.json", f"{a.RES}/gates/{session}.json")
                a.save_zip()

    def jobs():
        inj = ["--width", "1", "--inject-step", "1000"]
        return [
            (f"{kind}_s{s}", "clip1_end2000", battery, [*inj, "--seed", str(s)])
            for kind, battery in (("M2x3", "module2x3"), ("ECHO", "echo"))  # factorials first: they write the snapshots
            for s in range(1, 8)
        ]

    def command(cfg, battery, args, out):
        with open(f"{a.RES}/gates/{session}.json") as f:
            if not json.load(f)["PASS"]:
                raise SystemExit(f"gates/{session}.json is not PASS: no job runs")
        os.makedirs(out, exist_ok=True)
        with open(f"{out}/session_gate.json", "w") as f:
            json.dump({"session": session}, f)
        cmd = [sys.executable, "-m", "research.autopsy.mve", "--config", f"{a.RES}/cfg/{cfg}.yaml"]
        cmd += ["--battery", battery]
        if battery == "echo":
            cmd += ["--echo-arms", "none", "--echo-z", "30,300,3000,30000", "--echo-steps", "60", "--horizons", "60"]
        else:  # add 3 to --dose-taus for the tau = 3 arms
            cmd += ["--kind", "corrupt_batch", "--plant-coefs", "30", "--dose-taus", "0"]
            cmd += ["--placebo", "4", "--placebo-channels", "w", "--horizons", "20,100,300"]
        os.makedirs(f"{a.RES}/snap", exist_ok=True)  # outside the job folders, which the worker cleans; not zipped
        cmd += ["--snap", f"{a.RES}/snap/s{args[args.index('--seed') + 1]}.safetensors"]
        return cmd + ["--data-dir", a.DATA, "--out", out, *args]

    def summarize():
        """Only the failed jobs: the spec's factorial analysis reads the result JSONs in the zip."""
        failed = sorted(os.path.basename(p) for p in glob.glob(f"{a.RES}/done/*.failed"))
        with a.LOCK, open(f"{a.RES}/summary.json", "w") as f:
            json.dump({"failed_jobs": failed}, f, indent=1)

    a.gate, a.jobs, a.command, a.summarize = gate, jobs, command, summarize
    return a


if __name__ == "__main__":
    if not os.path.isdir(SRC):
        subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, REPO, SRC], check=True)
    runner = load_runner_a(f"{SRC}/notebooks/kaggle_11m_final_batch.py")
    try:
        runner.main()
    finally:  # about 1 GB of snapshots, not worth keeping in the notebook's output
        shutil.rmtree(f"{runner.RES}/snap", ignore_errors=True)
