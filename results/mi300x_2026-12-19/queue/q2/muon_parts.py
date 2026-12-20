"""Teacher, 20 Dec 2026: muon_bench at one --ns-steps, same arms and code, in an order that wastes less.
The four clean arms do not depend on c, so they run once, not once per c; results are saved after every part;
the slow exact-SVD arm goes last. Each ns value is its own process, seeded afresh (muon_bench trains its second
trunk from the RNG state its first one left), so trunks can differ from muon_bench's for the second ns value.
    python muon_parts.py INJECT NS OUT.json      (cwd = the PR #61 tree)"""
import json, os, sys
sys.path.insert(0, ".")
from research.repair import muon_bench as mb  # sets the cuBLAS variable before torch loads
from research.configs import load_config
from research.harness.determinism import seed_everything

inj, ns, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
DATA, STEPS, CS = "/shared-docker/oa/ckpt/data/proxy", 300, (30.0, 300.0, 3000.0)
cfg = load_config("research/experiments/proxy/config.yaml")
seed_everything(cfg.get("seed", 1337), deterministic=True)
trunk = mb.train_trunk(cfg, DATA, inj, ns_steps=ns)
names = list(mb.arms(DATA, inj, trunk[2]))
clean = [n for n in names if n.startswith("B*") and n != "B*_svd"]
spiked = [n for n in names if not n.startswith("B*") and n != "svd"]
assert sorted(clean + spiked + ["B*_svd", "svd"]) == sorted(names)
res = {f"c={c:g},ns={ns}": {} for c in CS}

def go(c, only):
    return mb.run(trunk, DATA, inj, STEPS, c, ns_steps=ns, only=only)

def add(c, got):
    r = res[f"c={c:g},ns={ns}"]
    r.update(got)
    for n, x in r.items():
        x["gap"] = sum(a - b for a, b in zip(x["losses"], r["B*_svd" if n.endswith("svd") else "B*"]["losses"]))
    with open(path + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(path + ".tmp", path)
    for n in got:
        print(f"c={c:g},ns={ns} {n:>12} gap={r[n]['gap']:+.4f} stalled={sum(v < 1 for v in r[n]['lift'])}", flush=True)

for first, rest in ((clean, spiked), (["B*_svd"], ["svd"])):
    base = go(CS[0], first)
    for c in CS:
        add(c, {n: dict(x) for n, x in base.items()})
    for c in CS:
        add(c, go(c, rest))
