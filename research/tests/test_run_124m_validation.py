"""CPU checks for the 124M runner's summary and for the Kaggle runner's syntax. Neither touches a GPU."""

import json
import math
import pathlib

from research.gpu import run_124m_validation as rv

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_summarize(tmp_path, monkeypatch):
    monkeypatch.setattr(rv, "OUT", str(tmp_path))
    hs = [1, 10, 50, 100]
    for s, (clean, spiked, wiped) in {1: (3.0, 3.2, 3.5), 2: (3.0, 3.1, 3.0), 3: (3.0, 3.3, 3.4)}.items():
        iso = [{"arm": "a|B*", "age": 0, "em": 0.1 * s, "ev": 0.2}, {"arm": "a|B0", "age": 0, "em": 1.0, "ev": 1.0}]
        vals = {"a|B*": clean, "a|B0": spiked, "a|Bvreset": wiped}
        arms = {a: {"val": {str(h): x for h in hs}} for a, x in vals.items()}
        res = {"seed": s, "arms": arms, "iso": iso, "horizons": hs, "ages": [0], "betas": [0.9, 0.95]}
        (tmp_path / f"seed{s}.json").write_text(json.dumps(res))
    assert rv.main(["--summarize"]) is None
    out = json.loads((tmp_path / "summary.json").read_text())
    assert math.isclose(out["damage"]["a|B0"]["100"]["mean"], 0.2)
    wipe = out["vs_B0_at_end"]["a|Bvreset"]
    assert wipe["n"] == 3 and wipe["seeds_worse_than_B0"] == 2  # seed 2: the wipe beat doing nothing
    assert out["protective_v"]["a"]["Bvreset"] == wipe
    iso = out["isochron"]
    assert math.isclose(iso["T"], 0.2)  # max over seeds 1-2 of min(em, ev)
    assert iso["false_date_rate"]["mean"] == 0.0  # seed 3's clean row: ev 0.2 is not above T, so no date
    assert iso["spiked"]["a|B0"]["detected"]["mean"] == 1.0  # em = ev = 1 > T: dated
    assert math.isfinite(iso["spiked"]["a|B0"]["by_age"]["0"]["mean"])


def test_kaggle_runner_configs_round_trip(tmp_path, monkeypatch):
    """The Kaggle runner's config files must read back with the same values, eps a float. Its first Kaggle run
    wrote them with json.dump: PyYAML read `1e-08` back as a string and AdamW failed all 24 jobs."""
    import importlib.util

    from research.configs import load_config

    for k, v in (("OA_WORK", str(tmp_path)), ("CUBLAS_WORKSPACE_CONFIG", ":4096:8"), ("WANDB_MODE", "disabled")):
        monkeypatch.setenv(k, v)  # the module sets the last two on import; monkeypatch restores them
    monkeypatch.chdir(ROOT)
    spec = importlib.util.spec_from_file_location("kaggle_runner", ROOT / "notebooks" / "kaggle_11m_final_batch.py")
    nb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nb)
    (tmp_path / "kaggle_11m_results" / "cfg").mkdir(parents=True)
    nb.write_configs()
    base, paths = load_config(nb.PILOT), sorted((tmp_path / "kaggle_11m_results" / "cfg").glob("*.yaml"))
    assert [p.name for p in paths] == ["clip0_end1200.yaml", "clip1_end1200.yaml", "clip1_end2000.yaml"]
    for p in paths:
        got = load_config(p)
        assert isinstance(got["optim"]["eps"], float) and got["optim"]["eps"] == 1e-8, got["optim"]
        want = json.loads(json.dumps(base))
        want["optim"]["grad_clip"] = got["optim"]["grad_clip"]
        want["train"].update(batch_size=32, grad_accum=2, max_steps=got["train"]["max_steps"])
        want["data"]["dir"] = nb.DATA
        assert got == want, p.name
