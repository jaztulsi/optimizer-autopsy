"""Runner A: the 11M proxy validation batch (A1 + A2) on free Kaggle GPUs. Never run it on a laptop.

Kaggle: Accelerator "GPU T4 x2", Internet on. Paste this file into one code cell (or import
notebooks/kaggle_11m_final_batch.ipynb), then Save Version -> Save & Run All. It writes
/kaggle/working/kaggle_11m_results.zip after every job. After a timeout, add the previous version's output as an
input and run again: finished jobs are skipped, a half-done job restarts.

Gate first: the CUDA noop fork gate (research/gpu/xproc_gate.py, two processes, strict max|dloss| == 0) or nothing runs.
A1, seeds 1-5, inject 1000: (a) a one-step corrupt batch with the trunk clip off, (b) a three-step surge with clip 1.0.
    Arms: B* (clean twin), B0 (do nothing), Bvreset (wipe v), RML@3 (undo m+v), Paired@0, Bzclip, Bspam.
A2, seeds 1-7, inject 1000 and 1800, clip 1.0: one corrupt step planted at 10x and 30x (G from the real spike).
    Arms: none, undo v, undo m+v, paired shrink, ZClip, SPAM (research/autopsy/keep.py says what each does).
Every comparison is B* vs. arms inside one process on one GPU. These are CUDA numbers: never pool or compare them
fork-by-fork with MI300X (ROCm) or prereg-v3 results. Batch 32 x 2 micro-batches (batch 64 runs out of memory on a
16 GB card), so the data differs from prereg-v3's batch 64. A1 forks stop at step 1199. A2 forks run to
step 1999, Spec 1's verdict step (docs/research/cycle_1_specs.md).
Damage is read at 1, 20, 100 and 200 steps after the spike and at the end.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # before anything imports torch
os.environ["WANDB_MODE"] = "disabled"

import glob
import json
import queue
import shutil
import statistics
import subprocess
import sys
import threading
import time
import zipfile

REPO = "https://github.com/jaztulsi/optimizer-autopsy.git"
BRANCH = os.environ.get("OA_BRANCH", "research/final-validation-runners")
WORK = os.environ.get("OA_WORK", "/kaggle/working")
RES, ZIP = f"{WORK}/kaggle_11m_results", f"{WORK}/kaggle_11m_results.zip"
SRC, DATA = "/tmp/oa/repo", "/tmp/oa/data/proxy"
HOURS = float(os.environ.get("OA_HOURS", "11"))  # Kaggle ends a session at 12 h; no new job starts after this
PILOT = "results/mi300x_2026-10-27/t1_pilot/config.yaml"  # prereg-v3's config
A1_ARMS = "B*,B0,Bvreset,RML@3,Bzclip,Bspam,Paired@0"
A2_ARMS = ["B*"] + [f"Px{c}{a}" for c in (10, 30) for a in ("", "|U_v@0", "|U_mv@0", "|Paired@0", "|Bzclip", "|Bspam")]
START, LOCK = time.time(), threading.Lock()


def sh(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def jobs():
    """(name, config, keep, mve args) in run order. Seeds go on the command line, so every job is seeded."""
    out = []
    for s in range(1, 6):
        out.append((f"A1_clipoff_s{s}", "clip0_end1200", A1_ARMS, ["--width", "1", "--inject-step", "1000"], s))
        out.append((f"A1_surge3_s{s}", "clip1_end1200", A1_ARMS, ["--width", "3", "--inject-step", "1000"], s))
    for inj in (1000, 1800):
        for s in range(1, 8):
            args = ["--width", "1", "--inject-step", str(inj)]
            out.append((f"A2_inj{inj}_s{s}", "clip1_end2000", ",".join(A2_ARMS), args, s))
    return [(n, c, k, [*a, "--seed", str(s)]) for n, c, k, a, s in out]


def write_configs():
    import yaml

    base = yaml.safe_load(open(PILOT))
    for clip, end in ((0.0, 1200), (1.0, 1200), (1.0, 2000)):
        cfg = json.loads(json.dumps(base))
        cfg["optim"]["grad_clip"] = clip  # 0.0 = the trunk clip is off in the trunk and in every fork
        cfg["train"].update(batch_size=32, grad_accum=2, max_steps=end)
        cfg["data"]["dir"] = DATA
        with open(f"{RES}/cfg/clip{clip:g}_end{end}.yaml", "w") as f:
            yaml.safe_dump(cfg, f)  # not json.dump: YAML 1.1 reads json's 1e-08 back as a string (f751e14)


def save_zip():
    with LOCK:
        with zipfile.ZipFile(ZIP + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
            for p in glob.glob(f"{RES}/**/*", recursive=True):
                if os.path.isfile(p) and not p.endswith((".safetensors", ".tmp")):
                    z.write(p, os.path.relpath(p, WORK))
        os.replace(ZIP + ".tmp", ZIP)


def restore():
    """Pick up a previous session's results from /kaggle/input (its folder, or its zip)."""
    if os.path.exists(f"{RES}/done"):
        return
    name = os.path.basename(RES)
    for d in glob.glob(f"/kaggle/input/**/{name}/done", recursive=True):
        shutil.copytree(os.path.dirname(d), RES, dirs_exist_ok=True)
        return
    for z in glob.glob(f"/kaggle/input/**/{name}.zip", recursive=True):
        zipfile.ZipFile(z).extractall(WORK)
        return


def gpus():
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    names = smi.stdout.splitlines() if smi.returncode == 0 else []
    n = len(names)
    if n == 0:
        raise SystemExit("no GPU: set Accelerator to GPU T4 x2")
    check = "import torch, sys; c = 'sm_%d%d' % torch.cuda.get_device_capability()\n"
    check += "sys.exit(c not in torch.cuda.get_arch_list())"  # P100 is sm_60: some torch builds dropped it
    if subprocess.run([sys.executable, "-c", check]).returncode:
        raise SystemExit(f"this torch build has no kernels for {names}: choose GPU T4 x2")
    return min(n, int(os.environ.get("OA_GPUS", n)))


def gate(n):
    """Strict noop gate: forks from one snapshot in separate processes, one per GPU, must match bitwise."""
    g = f"{RES}/gate"
    if os.path.exists(f"{g}/summary.json") and json.load(open(f"{g}/summary.json"))["PASS"]:
        return
    shutil.rmtree(g, ignore_errors=True)
    xg = [sys.executable, "-m", "research.gpu.xproc_gate"]
    sh([*xg, "prime", "--out", g, "--batch", "32"], env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    runs = [(i, f"gpu{i}") for i in range(n)] if n > 1 else [(0, "gpu0"), (0, "gpu0b")]  # 1 GPU: 2 processes on it
    procs = [
        subprocess.Popen(
            [*xg, "fork", "--out", g, "--batch", "32", "--tag", tag], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
        )
        for i, tag in runs
    ]
    if any(p.wait() for p in procs):
        raise SystemExit("gate fork crashed")
    sh([sys.executable, "-m", "research.gpu.xproc_gate", "compare", "--out", g])
    for f in glob.glob(f"{g}/*.safetensors"):
        os.remove(f)
    save_zip()
    if not json.load(open(f"{g}/summary.json"))["PASS"]:
        raise SystemExit("CUDA noop gate FAILED (max|dloss| > 0): nothing else runs. With 2 GPUs, try OA_GPUS=1.")


def command(cfg, keep, args, out):
    """One job's argv: A1 / A2 are the repair battery cut down to `keep` (research/autopsy/keep.py)."""
    cmd = [sys.executable, "-m", "research.autopsy.keep", "--keep", keep, "--", "--config", f"{RES}/cfg/{cfg}.yaml"]
    cmd += ["--kind", "corrupt_batch", "--battery", "repair", "--lag", "3", "--horizons", "1,20,100,200"]
    return cmd + ["--data-dir", DATA, "--out", out, *args]


def worker(gpu, q):
    while True:
        try:
            name, cfg, keep, args = q.get_nowait()
        except queue.Empty:
            return
        if time.time() - START > HOURS * 3600:
            print(f"[gpu{gpu}] past {HOURS} h: {name} left for the next session", flush=True)
            continue
        d = f"{RES}/{name}"
        shutil.rmtree(d, ignore_errors=True)  # ponytail: a half-done job restarts; mve's resume needs its snapshot
        cmd = command(cfg, keep, args, d)
        t = time.time()
        with open(f"{RES}/logs/{name}.log", "w") as log:
            rc = subprocess.run(
                cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log, stderr=log
            ).returncode
        for f in glob.glob(f"{d}/*.safetensors"):
            os.remove(f)
        with open(f"{RES}/done/{name}.{'ok' if rc == 0 else 'failed'}", "w") as f:
            f.write(f"{time.time() - t:.0f} s on gpu{gpu}, exit {rc}\n")
        print(f"[gpu{gpu}] {name}: exit {rc}, {time.time() - t:.0f} s", flush=True)
        summarize()
        save_zip()


def summarize():
    """damage = arm val - B* val, same seed and step: mean, sd and n over seeds per group, arm and step after spike."""
    rows = {}  # (group, arm, h) -> {job: damage}
    for p in glob.glob(f"{RES}/*_s*/*.json"):
        job, br = os.path.basename(os.path.dirname(p)), json.load(open(p))["branches"]
        ref = br.get("B*", {}).get("val", {})
        for arm, b in br.items():
            for k, v in b["val"].items():
                if k in ref:
                    h = int(k) - min(map(int, ref)) + 1
                    rows.setdefault((job.rsplit("_s", 1)[0], arm, h), {})[job] = v - ref[k]
    out = {}
    for (g, a, h), d in sorted(rows.items()):
        xs = list(d.values())
        out[f"{g} | {a} | h{h}"] = {"mean": statistics.mean(xs), "sd": statistics.stdev(xs) if len(xs) > 1 else None}
        out[f"{g} | {a} | h{h}"]["n"] = len(xs)
    # Spec 1 (docs/research/cycle_1_specs.md) on seed means at the end step. Pass: paired <= none + 0.005 in both
    # c = 30 cells. Falsified: paired removes less than half of (undo v - none) in either. Else inconclusive.
    spec1 = {}
    for g in ("A2_inj1000", "A2_inj1800"):
        hs = [h for gg, a, h in rows if gg == g and a == "Px30"]
        if hs:
            mean = {a: out.get(f"{g} | Px30{a} | h{max(hs)}", {}).get("mean") for a in ("", "|U_v@0", "|Paired@0")}
            none, uv, pd = mean[""], mean["|U_v@0"], mean["|Paired@0"]
            if None not in (none, uv, pd):
                share = (uv - pd) / (uv - none) if uv != none else None
                spec1[g] = {"h": max(hs), "none": none, "undo_v": uv, "paired": pd, "removed_share": share}
    if len(spec1) == 2:
        c = spec1.values()
        spec1["verdict"] = (
            "pass" if all(x["paired"] <= x["none"] + 0.005 for x in c)
            else "falsified" if any(x["removed_share"] is not None and x["removed_share"] < 0.5 for x in c)
            else "inconclusive"
        )  # fmt: skip
    out["spec1"] = spec1
    out["failed_jobs"] = sorted(os.path.basename(p) for p in glob.glob(f"{RES}/done/*.failed"))
    with LOCK, open(f"{RES}/summary.json", "w") as f:
        json.dump(out, f, indent=1)


def main():
    os.makedirs(WORK, exist_ok=True)
    restore()
    for sub in ("cfg", "logs", "done"):
        os.makedirs(f"{RES}/{sub}", exist_ok=True)
    if not os.path.isdir(SRC):
        sh(["git", "clone", "--depth", "1", "-b", BRANCH, REPO, SRC])
    os.chdir(SRC)
    sh([sys.executable, "-m", "pip", "install", "-q", "-r", "research/requirements.txt"])
    sh([sys.executable, "-c", "from research.harness.preflight import check_env; check_env()"])
    n = gpus()
    if not os.path.exists(f"{DATA}/train.bin"):
        sh([sys.executable, "-m", "research.data.prepare", "proxy", "--out-root", os.path.dirname(DATA)])
    write_configs()
    gate(n)
    q = queue.Queue()
    for j in jobs():
        if not glob.glob(f"{RES}/done/{j[0]}.*"):  # .ok or .failed: delete the marker to rerun a job
            q.put(j)
    print(f"{q.qsize()} jobs on {n} GPU(s)", flush=True)
    threads = [threading.Thread(target=worker, args=(i, q)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summarize()
    save_zip()
    left = [j[0] for j in jobs() if not glob.glob(f"{RES}/done/{j[0]}.*")]
    failed = glob.glob(f"{RES}/done/*.failed")
    msg = f"{len(failed)} jobs failed (see logs/), {len(left)} not run (run again with this output as an input)"
    print(msg if left or failed else "DONE")


if __name__ == "__main__":
    main()
