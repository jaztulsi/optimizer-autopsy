#!/usr/bin/env python3
"""GPU guard: refuse a test that repeats finished work, and report crashed, stuck or wasteful tests while they run.

gate NAME CMD...  exit 3 and say why if CMD repeats work already done, else exit 0. Run it in the test's code tree.
watch             one line per problem among the started tests; no output means healthy. sup.sh calls it every minute.
"""

import fcntl
import glob
import json
import os
import re
import subprocess
import sys
import time

B = os.environ.get("B", "/shared-docker/oa")
Q, CK = f"{B}/q2", f"{B}/ckpt"
X, V = f"{CK}/extra", f"{CK}/prereg_v3"
SILENT, ALONE, SLOW, FROZEN = 45, 90, 2.0, 5  # minutes without a saved byte; minutes with no like test; x like test; minutes
REPEAT = 0.25  # refuse above this share of arms already measured. B* and B0 alone are about 10% of a repair battery
START = re.compile(r"^(\S+) start (\d\d):(\d\d):(\d\d)(?: vram=\S+ \S+)?:? ?(.*)$")
END = re.compile(r"^(\S+) (done|FAILED|STOPPED|REFUSED)\b|^(\S+) (STOPPED)rc=")


# ---- what is a test? ----
def parse(cmd: str) -> tuple:
    """(program, {flag: values}): the same test written in another order, or with another output folder, matches."""
    t = cmd.split()
    at = [i for i, x in enumerate(t) if x.endswith((".py", ".sh")) or (i and t[i - 1] == "-m" and x.startswith("research."))]
    if len(at) != 1:
        return cmd, {}
    out: dict = {}
    flag = ""
    for x in t[at[0] + 1 :]:
        if x.startswith("--"):
            flag, _, x = x.partition("=")
            out.setdefault(flag, [])
            if not _:
                continue
        out.setdefault(flag, []).append(x)
    return os.path.basename(t[at[0]]), {k: v for k, v in out.items() if k not in ("--out", "--data-dir", "--data")}


def key(cmd: str, alike=False) -> str:
    """alike: also ignore which seed and which spike kind, for comparing run times."""
    prog, fl = parse(cmd)
    if alike:
        fl = {k: [re.sub(r"s\d+_inj", "s_inj", x) for x in v] for k, v in fl.items() if k not in ("--seed", "--kind", "--fault-bit")}
    return json.dumps([prog, sorted(fl.items())])


def finished(name: str) -> bool:
    return any(os.path.exists(p) for p in (f"{X}/{name}.done", f"{X}/{name}/.done", f"{V}/{name}/.done"))


def history() -> list:
    """Every start line in the queue logs, with how it ended (None = no end line yet)."""
    runs = []
    for path in sorted(glob.glob(f"{Q}/*.log")) + [f"{V}/queue.log"]:
        if os.path.basename(path) == "sup.log" or not os.path.exists(path):
            continue
        last: dict = {}
        for line in open(path, errors="replace"):
            if m := START.match(line):
                h, mi, s = map(int, m.group(2, 3, 4))
                last[m[1]] = {"name": m[1], "log": path, "t": h * 3600 + mi * 60 + s, "cmd": m[5].strip(), "how": None, "min": None}
                runs.append(last[m[1]])
            elif m := END.match(line):
                name, how = m[1] or m[3], m[2] or m[4]
                r = last.get(name)
                if r is None or r["how"]:
                    if how != "FAILED":
                        continue
                    r = {"name": name, "log": path, "t": 0, "cmd": ""}
                    runs.append(r)
                at = re.findall(r"(\d\d):(\d\d):(\d\d)", line)
                end = sum(int(a) * b for a, b in zip(at[-1], (3600, 60, 1))) if at else r["t"]
                r["how"], r["min"] = how, (end - r["t"]) % 86400 / 60
    return runs


def locked(name: str) -> bool:
    """The runners hold X/NAME/.lock for as long as the test runs, so this is the exact 'is it alive'."""
    try:
        with open(f"{X}/{name}/.lock") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True


def processes() -> dict:
    """{pid: (parent, state, cpu seconds, command)} of every python test process."""
    out = {}
    for d in glob.glob("/proc/[0-9]*"):
        try:
            cmd = open(f"{d}/cmdline").read().split("\0")
            st = open(f"{d}/stat").read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if "python" in os.path.basename(cmd[0]) and (f"{CK}/" in " ".join(cmd)):
            out[int(d[6:])] = (int(st[1]), st[0], (int(st[11]) + int(st[12])) / os.sysconf("SC_CLK_TCK"), " ".join(cmd))
    return {p: v for p, v in out.items() if v[0] not in out}  # drop workers of a listed process


# ---- before a test starts ----
def repeated_arms(argv: list) -> tuple:
    """(arms this mve call would run, those already measured with the same model, seed, step and spike, and where)."""
    sys.path.insert(0, os.getcwd())
    from research.autopsy import mve
    from research.configs import load_config

    a = mve.parser().parse_args(argv)
    if a.battery not in ("core", "repair", "chaos"):
        return [], {}  # appeal and echo rerun B0 on purpose, to read something new from it
    cfg = load_config(a.config)
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.betas:
        cfg["optim"]["betas"] = [float(b) for b in a.betas.split(",")]
    same_cfg = json.dumps([cfg[k] for k in ("model", "optim", "train")], sort_keys=True)
    b1, b2 = cfg["optim"]["betas"]
    kind = a.kind or a.battery
    if a.kind in mve.FAULTS:
        kind += f"-{a.fault_target}-i{a.fault_index}-bit{a.fault_bit}"

    def files(pat):
        return sorted({p for r in (f"{CK}/*/*", f"{CK}/*/*/*", "results/*/*", "results/*/*/*") for p in glob.glob(f"{r}/{pat}")})

    want = mve.expected_branches(a)
    if a.battery == "repair":  # its arm names come from the code, so read them off a finished run with the same switches
        sw = lambda v: ("--cwb" in v, "--c3" in v, v[v.index("--lag") + 1] if "--lag" in v else "3")  # noqa: E731
        for p in files("*_repair.json"):
            d = json.load(open(p))
            if sw(d["stamp"]["argv"]) == sw(argv) and len(d["branches"]) > len(want):
                want = list(d["branches"])
    have: dict = {}
    for p in files(f"*_inj{a.inject_step}_seed{cfg['seed']}_b{b1}-{b2}_*.json"):
        d = json.load(open(p))
        if json.dumps([d["stamp"]["cfg"][k] for k in ("model", "optim", "train")], sort_keys=True) != same_cfg:
            continue
        own = os.path.abspath(p).startswith(os.path.abspath(a.out) + "/")
        for arm in d["branches"]:
            if own and arm in want:
                want.remove(arm)  # mve resumes its own file and skips these by itself
            elif not own and (os.path.basename(p).startswith(f"{kind}_w{a.width}_") or re.match(r"B\*|Pl_|Dord#", arm)):
                have.setdefault(arm, os.path.basename(os.path.dirname(p)))
    return want, {k: have[k] for k in want if k in have}


def gate(name: str, argv: list) -> int:
    cmd = " ".join(argv)
    if finished(name):
        print(f"{name} is already done")
        return 3
    for r in history():
        if r["cmd"] and key(r["cmd"]) == key(cmd):
            if finished(r["name"]):
                print(f"the same test already finished as {r['name']}")
                return 3
            if r["name"] != name and r["how"] is None and locked(r["name"]):
                print(f"the same test is running now as {r['name']}")
                return 3
    prog, fl = parse(cmd)
    if prog.startswith("research.gpu.") and not fl:  # a fixed battery: did an earlier session run it on this chip?
        short = prog.rsplit(".", 1)[1]
        old = [p for p in glob.glob("results/mi300x_*/**/*.log", recursive=True) if short in open(p, errors="replace").read()]
        old += glob.glob(f"research/gpu/{short}_results.md")
        if old:
            print(f"an earlier session already ran it: {old[0]}")
            return 3
    if prog == "research.autopsy.mve":
        want, rep = repeated_arms(argv[argv.index(prog) + 1 :])
        if rep:
            msg = f"{len(rep)} of {len(want)} arms are already measured ({', '.join(list(rep)[:5])}; see {next(iter(rep.values()))})"
            if len(rep) > REPEAT * len(want):
                print(msg)
                return 3
            print(f"note: {msg}, under the limit", file=sys.stderr)
    return 0


# ---- while tests run ----
def saved(name: str) -> float:
    """When the test last wrote anything. Its start does not count as a save."""
    fs = glob.glob(f"{X}/{name}.log") + [p for p in glob.glob(f"{X}/{name}/**", recursive=True) if os.path.isfile(p)]
    return max((os.path.getmtime(p) for p in fs), default=0)


def gpu_use() -> int:
    if "GPU_USE" in os.environ:
        return int(os.environ["GPU_USE"])
    out = subprocess.run(["rocm-smi", "--showuse"], capture_output=True, text=True).stdout
    m = re.search(r"GPU use \(%\): (\d+)", out)
    return int(m[1]) if m else -1


def watch() -> list:
    now, runs, procs, bad = time.time(), history(), processes(), []
    state_path = f"{Q}/guard_state.json"
    old = json.load(open(state_path)) if os.path.exists(state_path) else {}
    new: dict = {"cpu": {}, "idle": 0}
    newest = {r["name"]: r for r in runs}  # a retry replaces the try before it
    tod = time.gmtime(now)
    tod = tod.tm_hour * 3600 + tod.tm_min * 60 + tod.tm_sec
    running = 0
    for name, r in newest.items():
        if finished(name) or r["how"] in ("done", "STOPPED", "REFUSED"):
            continue
        if r["how"] == "FAILED":
            bad.append(f"CRASHED {name}")
            continue
        mine = [p for p, v in procs.items() if re.search(rf"/{re.escape(name)}(/|\s|$|\.json)", v[3])]
        if not mine and not locked(name):
            bad.append(f"DIED {name}: it started, but it is not running and left no end line")
            continue
        if mine and all(procs[p][1] in "Tt" for p in mine):
            continue  # paused on purpose: nothing is lost and it uses no GPU time
        running += 1
        mins = (tod - r["t"]) % 86400 / 60
        like = [o["min"] for o in runs if o["how"] == "done" and o["cmd"] and r["cmd"] and key(o["cmd"], True) == key(r["cmd"], True)]
        limit = SLOW * max(like) if like else ALONE
        if mins > max(limit, 10):
            bad.append(f"TOO SLOW {name}: over {limit:.0f} min ({'2x the slowest test like it' if like else 'nothing like it to compare with'})")
        if min(mins, (now - saved(name)) / 60) > SILENT:
            bad.append(f"SAVES NOTHING {name}: no new result or log line for over {SILENT} min, a crash would lose that work")
        if os.path.exists(f"{X}/{name}.log"):
            with open(f"{X}/{name}.log", "rb") as f:
                f.seek(max(0, os.path.getsize(f.name) - 3000))
                tail = f.read()
            if b"Traceback (most recent" in tail or b"OutOfMemory" in tail:
                bad.append(f"ERROR TEXT in {name}.log")
    seen: dict = {}
    for p, (_, st, cpu, cmd) in procs.items():
        if st in "Tt":
            continue
        t0, c0 = old.get("cpu", {}).get(str(p), (now, cpu))
        if cpu - c0 > 2:
            t0, c0 = now, cpu
        new["cpu"][str(p)] = (t0, c0)
        if now - t0 > FROZEN * 60:
            bad.append(f"FROZEN process {p}: no work for over {FROZEN} min: {cmd[-90:]}")
        k = key(cmd)
        if k in seen:
            bad.append(f"TWICE: processes {seen[k]} and {p} run the same test")
        seen[k] = p
    use = gpu_use()
    if running and 0 <= use < 20:
        new["idle"] = old.get("idle", 0) + 1
    if new["idle"] >= 3:
        bad.append("GPU IDLE for three looks in a row while tests say they are running")
    with open(state_path + ".tmp", "w") as f:
        json.dump(new, f)
    os.replace(state_path + ".tmp", state_path)
    return bad


if __name__ == "__main__":
    if sys.argv[1] == "gate":
        sys.exit(gate(sys.argv[2], sys.argv[3:]))
    print("\n".join(watch()))
