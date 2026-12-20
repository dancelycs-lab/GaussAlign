"""Publication-level checks that do not require external data or model weights."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from experiments.analysis.paper_tables import tables, read
from reproduce import compare, validate_pairs

ROOT = Path(__file__).resolve().parents[1]


def test_table_values_and_timing_sources():
    data = tables()
    assert [len(rows) for rows in data.values()] == [5, 10, 14, 12, 3, 3, 4]
    assert data["IV"][-1]["mean_s"] == "2.234"
    assert data["V"][-1]["joint"] == "10/10"
    indoor = {r["method"]: r for r in data["VI"]}
    assert indoor["fcgf"]["joint"] == "4/82"
    assert indoor["ours"]["joint"] == "61/82"
    assert data["VII"][0]["scannet"] == "37/82"
    assert data["VIII"][1]["kept_pct"] == "10.31"
    assert data["IX"][-1]["joint"] == "11/20"
    assert data["X"][-1]["full"] == 61


def test_table_vii_distinguishes_candidate_count_from_gating():
    rows = tables()["VII"][-3:]
    assert [r["method"] for r in rows] == ["four_ungated", "five_ungated", "full"]
    assert [(r["gsa"], r["scannet"]) for r in rows] == [
        ("12/13", "-"), ("13/13", "62/82"), ("13/13", "61/82"),
    ]
    assert all((r["independent"], r["stress"]) == ("20/20", "30/30") for r in rows)


def test_candidate_controls():
    rows = read("selection_controls")
    assert len({(r["pair"], r["method"]) for r in rows}) == len(rows) == 189
    for method, count, wins in (("four_ungated", 4, 12), ("five_ungated", 5, 13), ("full", 5, 13)):
        group = [r for r in rows if r["method"] == method and r["suite"] == "gsa"]
        assert len(group) == 13 and sum(int(r["success"]) for r in group) == wins
        assert all(len(r["scores"].split(";")) == count for r in group)


def test_report_is_standalone_and_refuses_overwrite(tmp_path):
    out = tmp_path / "tables"
    cmd = [sys.executable, str(ROOT / "reproduce.py"), "report", "--out", str(out)]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run(cmd, cwd=tmp_path, env=env, check=True)
    assert len(list(out.glob("*.csv"))) == 7
    result = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode and "already exists" in result.stderr


def test_compare_uses_each_pair():
    rows = read("stress")
    rows[0]["rte"] = "0.99"
    summary, changed = compare(rows, ROOT / "reference/stress.csv")
    assert changed == [rows[0]["pair"]]
    assert summary["differing_pairs"] == 1
    with pytest.raises(ValueError, match="repeated pair"):
        compare(rows[1:] + [rows[1]], ROOT / "reference/stress.csv")


def test_missing_input_directory(tmp_path):
    with pytest.raises(ValueError, match="20 named NPZ"):
        validate_pairs(tmp_path, ["independent"], ROOT / "reference")
