"""Run the localizer on captured spikes and their leave-one-out normal steps; write one JSON each plus a report.

GPU only (CLAUDE.md §1). `--manifest` keeps only qualifying spikes; `--resume` skips runs the saved report has.

    python -m research.gpu.localize_run --run results/spikes/<run_id>
    python -m research.gpu.localize_run --battery results/spikes --manifest <k2.json>
    python -m research.gpu.localize_run --run ... --no-eig        # no-HVP localizer only

Leave-one-out scoring of normal steps needs >= min_steps + 1 of them (4 at the default); capture keeps 6.
"""

from __future__ import annotations

import os

# Must precede any torch import; a launcher that already set it wins (setdefault).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

PROBE_STEP = 10_000  # the fixed probe batch, the same one curvature_run uses
REPORT = "localize_report.json"
RESUME_IGNORES = ("resume",)  # every other arg must match the saved report's to resume it

GAP = (
    "run.json has no 'normal_vbars': research/spikes/capture.py saved the normal-step snapshots without "
    "their v_bar (capture runs before 2026-11-22 did), so there is nothing to derive thresholds from; re-capture."
)


# ---- reading a capture run (no torch) -----------------------------------------------------------------


def load_run(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "run.json")) as f:
        return json.load(f)


def run_kind(run: dict) -> str:
    return run["recipe"]["kind"] if run.get("recipe") else "natural"


def normal_pairs(run: dict) -> list[tuple[str, str]]:
    """(snapshot path, v_bar path) for each matched normal step, in run.json order."""
    snaps = run.get("normal_snapshots") or []
    vbars = run.get("normal_vbars")
    if vbars is None:
        raise ValueError(GAP)
    if len(vbars) != len(snaps):
        raise ValueError(f"{len(snaps)} normal snapshots but {len(vbars)} normal v_bars in run.json")
    return list(zip(snaps, vbars))


def trigger_key(run: dict, t0: int) -> tuple:
    """What identifies a trigger across run.json and a K2 manifest entry (paths can move, these cannot)."""
    rec = run.get("recipe")
    cause = (rec["kind"], rec["inject_step"], None) if rec else ("natural", None, run.get("stress"))
    return (run["config_path"], json.dumps(run.get("overrides") or {}, sort_keys=True), run["seed"], *cause, int(t0))


def manifest_keys(path: str) -> set[tuple]:
    """`trigger_key`s of every entry in a K2 manifest (spikes/k2.py): the triggers that qualified."""
    from research.spikes.k2 import load_k2

    keys = set()
    for e in load_k2(path).entries:
        cause = (e.recipe, e.inject_step, None) if e.recipe else ("natural", None, e.recipe_params.get("stress"))
        keys.add((e.config_path, json.dumps(e.config_overrides or {}, sort_keys=True), e.seed, *cause, int(e.t0)))
    return keys


def select_triggers(run: dict, keys: set | None) -> tuple[list[dict], list[dict]]:
    """(kept, skipped) triggers: all are kept without a manifest, else only those it lists."""
    if keys is None:
        return list(run["triggers"]), []
    kept = [t for t in run["triggers"] if trigger_key(run, t["t0"]) in keys]
    skipped = [t for t in run["triggers"] if trigger_key(run, t["t0"]) not in keys]
    return kept, skipped


def leave_one_out(items: list, min_steps: int) -> tuple[list[tuple[int, list]], list[int]]:
    """([(i, the other items)], [skipped i]): normal step i is scored against the others, if >= min_steps remain."""
    jobs, skipped = [], []
    for i in range(len(items)):
        others = items[:i] + items[i + 1 :]
        if len(others) >= min_steps:
            jobs.append((i, others))
        else:
            skipped.append(i)
    return jobs, skipped


def write_json(path: str, obj) -> None:
    """Write via a temp file, so an interrupted write never leaves half a JSON behind."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def row_for(run: dict, loc: dict, label: str, summary_stats) -> dict:
    return {**summary_stats(loc), "label": label, "seed": run["seed"], "kind": run_kind(run), "run_id": run["run_id"]}


# ---- one run (torch) ------------------------------------------------------------------------------


def localize_kwargs(cfg: dict, args) -> dict:
    """The `localize_spike` settings shared by every spike and normal step of a run."""
    return dict(
        use_eig=not args.no_eig,
        k=args.k,
        eps=cfg["optim"].get("eps", 1e-8),
        groups=args.groups,
        n_head=cfg["model"]["n_head"],
        k_select=args.k_select,
        min_steps=args.min_steps,
        mem_budget_gb=args.mem_gb,
    )


def build_env(run: dict, args, device: str = "cuda"):
    """(model, opt, kwargs for localize_spike) for this run, reseeded from its config."""
    from research.configs import load_config
    from research.data.prepare import PRESETS, get_batch, prepare, resolve_data_dir
    from research.harness.determinism import seed_everything
    from research.harness.trunk import build_model_opt
    from research.localizer.pipeline import trunk_microbatches

    cfg = load_config(run["config_path"], run.get("overrides") or {})
    # Reseed only: main() locked the deterministic algorithms once, before CUDA started. Doing that again here
    # raised "CUDA is already initialized" on the second run of a battery (MI300X, 2026-12-19).
    seed_everything(cfg.get("seed", 1337), deterministic=False)
    preset = run.get("data_preset", "proxy")
    try:
        data_dir = resolve_data_dir(preset)
    except FileNotFoundError:
        data_dir = prepare(PRESETS[preset])
    model, opt = build_model_opt(cfg, device)
    kw = localize_kwargs(cfg, args)
    kw["probe_batch"] = get_batch("train", PROBE_STEP, args.probe, cfg["model"]["block_size"], data_dir, device)
    kw["microbatches"] = trunk_microbatches(cfg, data_dir, n_micro=args.micro, device=device)
    return model, opt, kw


def run_one(run_dir: str, args, out_dir: str, keys: set | None = None) -> list[dict]:
    """Localize the kept triggers of one capture run, then its leave-one-out normal steps; returns summary rows."""
    import torch
    from safetensors.torch import load_file

    from research.harness.snapshot import load
    from research.localizer.pipeline import localize_spike, summary_stats

    run = load_run(run_dir)
    pairs = normal_pairs(run)
    kept, skipped = select_triggers(run, keys)
    for trig in skipped:
        print(f"skip spike t0={trig['t0']} in {run['run_id']}: not in the manifest (did not qualify)")
    model, opt, kw = build_env(run, args)
    normals = [(load(s), load_file(v)) for s, v in pairs]
    rows = []

    def emit(name, loc, label, t):
        payload = {
            "run_id": run["run_id"],
            "seed": run["seed"],
            "kind": run_kind(run),
            "label": label,
            "t": t,
            "localization": loc,
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
        }
        path = os.path.join(out_dir, name)
        write_json(path, payload)
        print(f"wrote {path}  selected={loc['selected']}")
        rows.append(row_for(run, loc, label, summary_stats))

    for trig in kept:
        t0_snap, t0_vbar = load(trig["t0_snapshot"]), load_file(trig["vbar"])
        loc = localize_spike(model, opt, t0_snap, t0_vbar, normals, t=trig["t0"], **kw)
        emit(f"{run['run_id']}_t{trig['t0']}.json", loc, "spike", trig["t0"])

    if not args.no_normals:
        jobs, too_few = leave_one_out(normals, args.min_steps)
        for i in too_few:
            print(f"skip normal {normals[i][0]['step']}: fewer than {args.min_steps} other normal steps")
        for i, others in jobs:
            snap, vb = normals[i]
            loc = localize_spike(model, opt, snap, vb, others, **kw)
            emit(f"{run['run_id']}_normal{snap['step']}.json", loc, "normal", int(snap["step"]))
    return rows


# ---- many runs (no torch) ---------------------------------------------------------------------------


def start_report(path: str, run_dirs: list[str], args, resume: bool) -> dict:
    """A fresh report, or with `resume` the saved one (its args must match these)."""
    saved_args = {k: v for k, v in vars(args).items() if k not in RESUME_IGNORES}
    if resume and os.path.exists(path):
        with open(path) as f:
            rep = json.load(f)
        old = {k: v for k, v in rep.get("args", {}).items() if k not in RESUME_IGNORES}
        diff = sorted(k for k in set(old) | set(saved_args) if old.get(k) != saved_args.get(k))
        if diff:
            raise SystemExit(f"cannot resume {path}: these arguments differ from the saved run: {diff}")
        rep["runs"], rep["failed"] = run_dirs, []
        return rep
    return {"runs": run_dirs, "args": saved_args, "done_runs": [], "failed": [], "rows": []}


def run_all(run_dirs: list[str], args, out_dir: str, run_fn=run_one, keys: set | None = None) -> dict:
    """`run_fn` on every run dir; a run that raises is recorded and the rest go on. The report is saved after each."""
    from research.localizer.validate import report

    path = os.path.join(out_dir, REPORT)
    rep = start_report(path, run_dirs, args, args.resume)
    for d in run_dirs:
        if d in rep["done_runs"]:
            print(f"resume: {d} is already done")
            continue
        try:
            rows = run_fn(d, args, out_dir, keys)
        except Exception as e:  # one bad run must not cost the rest of an unattended battery
            traceback.print_exc()
            rep["failed"].append({"run": d, "error": f"{type(e).__name__}: {e}"[:500]})
        else:
            rep["rows"].extend(rows)
            rep["done_runs"].append(d)
        rep.update(report(rep["rows"]))
        write_json(path, rep)
    print(f"wrote {path}: {len(rep['done_runs'])} runs done, {len(rep['failed'])} failed")
    return rep


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Localizer on captured spikes (Weeks 6-7).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="one capture run directory (has run.json)")
    src.add_argument("--battery", help="a folder; every */run.json under it is localized")
    ap.add_argument("--out", default=os.path.join(os.environ.get("EVIDENCE_OUT", "results"), "localize"))
    ap.add_argument("--manifest", help="a K2 manifest (spikes/k2.py): localize only the spikes it lists")
    ap.add_argument("--resume", action="store_true", help="skip runs the saved report already has")
    ap.add_argument("-k", type=int, default=5, help="eigenpairs of H~")
    ap.add_argument("--k-select", type=int, default=5, help="max groups to select")
    ap.add_argument("--groups", choices=("tensor", "head"), default="tensor")
    ap.add_argument("--probe", type=int, default=4, help="probe batch size (sequences)")
    ap.add_argument("--micro", type=int, default=4, help="microbatches per step for the directional SNR")
    ap.add_argument("--min-steps", type=int, default=3, help="minimum normal steps behind a threshold")
    ap.add_argument("--mem-gb", type=float, default=6.0, help="host RAM budget for the Lanczos basis")
    ap.add_argument("--no-eig", action="store_true", help="no-HVP localizer (drift only)")
    ap.add_argument("--no-normals", action="store_true", help="skip leave-one-out scoring of normal steps")
    return ap.parse_args(argv)


def find_runs(args) -> list[str]:
    if args.run:
        return [args.run]
    runs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.battery, "**", "run.json"), recursive=True))
    if not runs:
        raise SystemExit(f"no run.json found under {args.battery}")
    return runs


def main() -> None:
    args = parse_args()

    import torch

    from research.harness.determinism import seed_everything

    if not torch.cuda.is_available():  # does not initialize CUDA
        raise SystemExit("GPU required -- run on the AMD GPU, never on a laptop (CLAUDE.md §1).")
    seed_everything(1337, deterministic=True)  # once, before any CUDA op; build_env reseeds each run

    os.makedirs(args.out, exist_ok=True)
    keys = manifest_keys(args.manifest) if args.manifest else None
    if keys is not None and not keys:
        raise SystemExit(f"{args.manifest} lists no spikes: every spike would be skipped")
    rep = run_all(find_runs(args), args, args.out, keys=keys)
    for stat, s in rep["separation"].items():
        print(f"  {stat:>16}: spike-vs-normal AUC = {s['auc']}  ({s['n_spike']} spikes, {s['n_normal']} normal)")
    if rep["failed"]:
        raise SystemExit(f"{len(rep['failed'])} run(s) failed: {[f['run'] for f in rep['failed']]}; fix, then --resume")


if __name__ == "__main__":
    main()
