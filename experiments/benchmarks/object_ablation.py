"""Evaluate the object ablations and pose selection controls in Table VII."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

from experiments.benchmarks.run_experiments import run_method
from gaussalign.geometry import registration_errors
from gaussalign.io import load_pair

METHODS = {
    "no_rgb_desc": "ours_no_color",
    "no_shape_desc": "ours_no_covariance",
    "no_opacity_desc": "ours_no_opacity",
    "no_graph": "ours_no_compatibility",
    "no_vote": "ours_no_hough",
    "spatial_refit": "ours_no_gaussian_refine",
    "single": "ours_single_scale",
    "four_ungated": "ours_four",
    "five_ungated": "ours_ungated",
    "full": "ours",
}


def evaluate(job):
    suite, path = job
    src, tgt, truth, metadata = load_pair(path)
    seed = int(metadata["seed"])
    rows = []
    for name, method in METHODS.items():
        if suite == "gsa" and name not in ("single", "four_ungated", "five_ungated", "full"):
            continue
        pose, info = run_method(method, src, tgt, seed)
        err = registration_errors(pose, truth, float(metadata["scene_extent"]))
        ok = err["rre_deg"] < 5 and err["rte"] < .05 and err["rse_percent"] < 5
        rows.append(dict(suite=suite, pair=path.stem, seed=seed, method=name, **err,
                         success=int(ok), selected=info.get("selected_hypothesis", "single_gaussian"),
                         scores=info.get("hypothesis_scores", "")))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="trusted parent directory of object NPZ suites")
    parser.add_argument("out", type=Path)
    parser.add_argument("--suites", nargs="+", choices=["independent", "stress", "gsa"],
                        default=["independent", "stress"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "reference"
    jobs = []
    for suite in dict.fromkeys(args.suites):
        with (root / f"{suite}.csv").open(newline="") as handle:
            names = {r["pair"] for r in csv.DictReader(handle) if r["variant"] == "full"}
        paths = sorted(p for p in (args.pairs / suite).glob("*.npz") if not p.name.startswith("."))
        if {p.stem for p in paths} != names:
            parser.error(f"Unexpected pair names under {args.pairs / suite}")
        jobs.extend((suite, path) for path in paths)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="") as handle, ProcessPoolExecutor(args.workers) as pool:
        results = []
        for batch in pool.map(evaluate, jobs):
            if not results:
                writer = csv.DictWriter(handle, fieldnames=list(batch[0]))
                writer.writeheader()
            writer.writerows(batch)
            handle.flush()
            results.extend(batch)
    for suite in dict.fromkeys(args.suites):
        for method in METHODS:
            group = [r for r in results if r["suite"] == suite and r["method"] == method]
            if group:
                print(suite, method, f"{sum(r['success'] for r in group)}/{len(group)}")


if __name__ == "__main__":
    main()
