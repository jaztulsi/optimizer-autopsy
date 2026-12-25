"""CPU tests for the torch-free pieces of research/gpu/localize_run.py, on a fake capture run.json."""

import json
from dataclasses import replace

import pytest

from research.gpu import localize_run as lr
from research.spikes.k2 import K2Manifest, SpikeEntry, save_k2


def _run(run_id="lr_bump-i160-s1", seed=1, t0s=(161, 300), n_normal=6):
    return {
        "run_id": run_id,
        "seed": seed,
        "config_path": "research/experiments/proxy/config.yaml",
        "overrides": {"seed": seed},
        "recipe": {"kind": "lr_bump", "inject_step": 160},
        "triggers": [{"t0": t, "t0_snapshot": f"t0_{t}.safetensors", "vbar": f"vbar_{t}.safetensors"} for t in t0s],
        "normal_snapshots": [f"normal_{20 * i}.safetensors" for i in range(n_normal)],
        "normal_vbars": [f"normal_vbar_{20 * i}.safetensors" for i in range(n_normal)],
    }


def _entry(run, t0):
    """A K2 entry for `run`'s trigger at t0, with the fields the key reads set the way k2.entries_from_run sets them."""
    rec = run["recipe"]
    return SpikeEntry(
        entry_id=f"{rec['kind']}-i{rec['inject_step']}-s{run['seed']}-t{t0}",
        source="induced",
        recipe=rec["kind"],
        recipe_params={},
        inject_step=rec["inject_step"],
        width=1,
        seed=run["seed"],
        config_path=run["config_path"],
        config_overrides=run["overrides"],
        data_preset="proxy",
        data_revision="x",
        t0=t0,
        peak_step=t0 + 1,
        peak_ratio=3.0,
        lead=1,
        detection_mode="onset",
        detector_params={},
        trigger_stat={},
        t0_snapshot_uri="/elsewhere/t0.safetensors",  # paths may move; the key must not depend on them
        fork_snapshot_uri="/elsewhere/fork.safetensors",
        fork_step=160,
        vbar_uri="/elsewhere/vbar.safetensors",
        normal_snapshot_uris=(),
    )


def _row(run_id, label="spike"):
    """The shape `row_for` gives: `pipeline.summary_stats` plus label, seed, kind, run_id."""
    stats = {"t": 161, "max_drift_ratio": 2.0, "max_score": 2.0, "psi_k": 0.5, "n_selected": 1, "selected": ["a"]}
    return {**stats, "label": label, "seed": 0, "kind": "lr_bump", "run_id": run_id}


def _args(tmp_path, **kw):
    a = lr.parse_args(["--battery", str(tmp_path), "--out", str(tmp_path / "out")])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


# ---- reading a run -----------------------------------------------------------------------------------


def test_normal_pairs_and_the_old_capture_gap():
    run = _run(n_normal=2)
    assert lr.normal_pairs(run) == [
        ("normal_0.safetensors", "normal_vbar_0.safetensors"),
        ("normal_20.safetensors", "normal_vbar_20.safetensors"),
    ]
    with pytest.raises(ValueError, match="normal_vbars"):
        lr.normal_pairs({**run, "normal_vbars": None})
    with pytest.raises(ValueError, match="2 normal snapshots but 1"):
        lr.normal_pairs({**run, "normal_vbars": run["normal_vbars"][:1]})
    assert lr.run_kind(run) == "lr_bump" and lr.run_kind({**run, "recipe": None}) == "natural"


def test_load_run_reads_run_json(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps(_run()))
    assert lr.load_run(str(tmp_path))["run_id"] == "lr_bump-i160-s1"


# ---- --manifest --------------------------------------------------------------------------------------


def test_manifest_keeps_only_the_spikes_it_lists(tmp_path):
    run = _run(t0s=(161, 300))
    path = tmp_path / "k2.json"
    save_k2(K2Manifest(entries=[_entry(run, 161)]), str(path))
    keys = lr.manifest_keys(str(path))
    kept, skipped = lr.select_triggers(run, keys)
    assert [t["t0"] for t in kept] == [161] and [t["t0"] for t in skipped] == [300]
    # the same t0 in a different seed's run, or under other overrides, is a different spike
    assert lr.select_triggers(_run(seed=2), keys)[0] == []
    assert lr.select_triggers({**run, "overrides": {"seed": 1, "train.batch_size": 8}}, keys)[0] == []
    # without a manifest every trigger is kept
    assert lr.select_triggers(run, None) == (run["triggers"], [])


def test_manifest_key_for_a_natural_spike(tmp_path):
    run = {**_run(), "recipe": None, "stress": "lr_x3"}
    e = replace(_entry(_run(), 161), recipe=None, inject_step=None, source="natural", recipe_params={"stress": "lr_x3"})
    path = tmp_path / "k2.json"
    save_k2(K2Manifest(entries=[e]), str(path))
    kept, _ = lr.select_triggers(run, lr.manifest_keys(str(path)))
    assert [t["t0"] for t in kept] == [161]
    assert lr.select_triggers({**run, "stress": "other"}, lr.manifest_keys(str(path)))[0] == []


# ---- leave one out -----------------------------------------------------------------------------------


def test_leave_one_out_pairs_each_normal_with_the_others():
    jobs, skipped = lr.leave_one_out(["a", "b", "c", "d"], min_steps=3)
    assert jobs == [(0, ["b", "c", "d"]), (1, ["a", "c", "d"]), (2, ["a", "b", "d"]), (3, ["a", "b", "c"])]
    assert skipped == []
    jobs, skipped = lr.leave_one_out(["a", "b", "c"], min_steps=3)
    assert jobs == [] and skipped == [0, 1, 2]


def test_localize_kwargs_reads_the_config(tmp_path):
    cfg = {"optim": {"eps": 1e-6}, "model": {"n_head": 6}}
    kw = lr.localize_kwargs(cfg, _args(tmp_path, no_eig=True, k=7))
    assert kw["eps"] == 1e-6 and kw["n_head"] == 6 and kw["use_eig"] is False and kw["k"] == 7


# ---- run_all: failures, saving after every run, --resume ----------------------------------------------


def test_run_all_records_a_failure_and_saves_after_every_run(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    report_path = out / lr.REPORT
    seen = []

    def fake(run_dir, args, out_dir, keys):
        if seen:  # by the second run, the first one's rows are already on disk
            saved = json.loads(report_path.read_text())
            assert saved["done_runs"] == ["r0"] and len(saved["rows"]) == 1
        seen.append(run_dir)
        if run_dir == "r1":
            raise RuntimeError("CUDA is already initialized")
        return [_row(run_dir)]

    rep = lr.run_all(["r0", "r1", "r2"], _args(tmp_path, resume=False), str(out), run_fn=fake)
    assert seen == ["r0", "r1", "r2"]
    assert rep["done_runs"] == ["r0", "r2"] and len(rep["rows"]) == 2
    assert rep["failed"] == [{"run": "r1", "error": "RuntimeError: CUDA is already initialized"}]
    assert json.loads(report_path.read_text())["failed"] == rep["failed"]
    assert rep["separation"]["psi_k"]["n_spike"] == 2


def test_resume_skips_done_runs_and_retries_failed_ones(tmp_path):
    out = tmp_path / "out"
    out.mkdir()

    def first(run_dir, args, out_dir, keys):
        if run_dir == "r1":
            raise ValueError("boom")
        return [_row(run_dir, "normal")]

    lr.run_all(["r0", "r1"], _args(tmp_path, resume=False), str(out), run_fn=first)

    seen = []

    def second(run_dir, args, out_dir, keys):
        seen.append(run_dir)
        return [_row(run_dir, "normal")]

    rep = lr.run_all(["r0", "r1"], _args(tmp_path, resume=True), str(out), run_fn=second)
    assert seen == ["r1"]
    assert rep["done_runs"] == ["r0", "r1"] and rep["failed"] == [] and len(rep["rows"]) == 2

    with pytest.raises(SystemExit, match="'k'"):  # a resumed report must come from the same settings
        lr.run_all(["r0", "r1"], _args(tmp_path, resume=True, k=9), str(out), run_fn=second)


def test_without_resume_an_old_report_is_started_over(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / lr.REPORT).write_text(json.dumps({"done_runs": ["r0"], "rows": [], "args": {}}))
    seen = []
    lr.run_all(["r0"], _args(tmp_path, resume=False), str(out), run_fn=lambda d, *a: seen.append(d) or [])
    assert seen == ["r0"]


def test_find_runs(tmp_path):
    for name in ("b", "a"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text("{}")
    assert lr.find_runs(_args(tmp_path)) == [str(tmp_path / "a"), str(tmp_path / "b")]
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="no run.json"):
        lr.find_runs(_args(tmp_path / "empty"))


def test_build_env_reseeds_without_the_cuda_assert(tmp_path, monkeypatch):
    # The MI300X crash of 2026-12-19: the 2nd run of a battery called seed_everything(deterministic=True) after the
    # 1st had started CUDA. Here CUDA "is initialized" from the start; build_env must still work, and reseed.
    import torch

    from research import configs
    from research.data import prepare
    from research.harness import trunk
    from research.localizer import pipeline

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    cfg = {"seed": 5, "optim": {}, "model": {"n_head": 2, "block_size": 4}}
    monkeypatch.setattr(configs, "load_config", lambda path, overrides: cfg)
    monkeypatch.setattr(prepare, "resolve_data_dir", lambda preset: str(tmp_path))
    monkeypatch.setattr(prepare, "get_batch", lambda *a: "probe")
    monkeypatch.setattr(trunk, "build_model_opt", lambda cfg, device: ("model", "opt"))
    monkeypatch.setattr(pipeline, "trunk_microbatches", lambda *a, **kw: "micro")

    draws = []
    for _ in range(2):  # two runs in one process, as in --battery
        model, opt, kw = lr.build_env(_run(), _args(tmp_path), device="cpu")
        draws.append(torch.rand(1).item())
    assert (model, opt, kw["probe_batch"], kw["microbatches"]) == ("model", "opt", "probe", "micro")
    assert draws[0] == draws[1]  # reseeded from the run's config each time

    from research.harness.determinism import seed_everything

    with pytest.raises(RuntimeError, match="already initialized"):  # the old call, so this test can fail
        seed_everything(5, deterministic=True)
