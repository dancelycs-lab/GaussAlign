"""Offline consistency of the two independently stored sensitivity sweeps."""
import csv
from pathlib import Path
from experiments.analysis.summarize_robustness import read
from statistics import median

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("method", ["ours", "fpfh_ransac"])
def test_sensitivity_lineages(method):
    data = [read(ROOT / folder / "robustness.csv", method)
            for folder in ("reference", "reference_linux")]
    original, linux = data
    assert len(original) == len(linux) == 25
    for k in original:
        assert len(original[k]) == 10
        assert {j: r[0] for j, r in original[k].items()} == {j: r[0] for j, r in linux[k].items()}
    if method == "ours":
        for rows, rre in zip(data, (173.080, 165.012)):
            group = rows["color_gain", .6]
            assert sum(row[0] for row in group.values()) == 2
            assert round(median(row[1] for row in group.values()), 3) == rre


def test_reject_duplicate(tmp_path):
    with (ROOT / "reference/robustness.csv").open() as f:
        reader = csv.DictReader(f)
        sample = next(row for row in reader if row["method"] == "ours")
    path = tmp_path / "duplicate.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sample))
        writer.writeheader()
        writer.writerows([sample, sample])
    with pytest.raises(ValueError, match="Duplicate"):
        read(path, "ours")
