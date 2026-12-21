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


def test_kaggle_runner_parses():
    path = ROOT / "notebooks" / "kaggle_11m_final_batch.py"
    compile(path.read_text(), str(path), "exec")
