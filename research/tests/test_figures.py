"""research/analysis/figures.py builds every paper figure and table from committed results, and the numbers in the
tables match the ones already reported (docs/research/kaggle_11m_results.md, docs/prereg_v3_results.md,
docs/theory_results.md, docs/theory/kernel_fix_hypotheses.md)."""

import pytest

from research.analysis import figures as fg


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    d = tmp_path_factory.mktemp("paper")
    fg.main(["--out", str(d)])
    return d


def test_every_file_is_written_with_its_source(out):
    pdfs = sorted(p.name for p in (out / "figures").iterdir())
    assert pdfs == ["fig1_protective_v.pdf", "fig2_factorial.pdf", "fig3_ceiling.pdf", "fig4_dose_kernel.pdf"]
    assert all((out / "figures" / p).read_bytes()[:5] == b"%PDF-" for p in pdfs)
    texs = sorted((out / "tables").iterdir())
    assert len(texs) == 5
    assert all(t.read_text().startswith("% source: results/") for t in texs)


def test_headline_numbers_match_the_reported_ones(out):
    t = {p.stem.split("_")[0]: p.read_text() for p in (out / "tables").iterdir()}
    assert "0.0209 $\\pm$" in t["table1a"]  # CUDA no repair, spike at 1000
    assert "0.0006 $\\pm$" in t["table1a"]  # CUDA undo m+v
    assert "0.1928 $\\pm$" in t["table1b"]  # MI300X undo v, prereg-v3 Effects table 0.19278
    assert "(4)" not in t["table1b"]  # MI300X Paired Shrink: only seeds with both spike steps (seed 7 has one)
    assert "0.01755" in t["table2"] and "0.00934" in t["table2"]  # MLP main effect, outside residual
    assert "Verdict: holds" in t["table4"]


def test_kernel_under_prediction_count(tmp_path):
    sc = fg.cdk.score(fg.pv.load(str(fg.ROOT / fg.MI_V3)))
    assert fg.fig4(sc, tmp_path / "f.pdf") == (63, 64)
