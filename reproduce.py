"""Summarize the paper or rerun the default estimator on trusted benchmark pairs."""
import argparse
import csv
import math
import os
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
SUITES = {"objects": ("independent", "stress"), "scannet": ("scannet",), "gsa": ("gsa",)}
SUITES["all"] = (*SUITES["objects"], "gsa", "scannet")
EXPECTED = {"independent": 20, "stress": 30, "gsa": 13, "scannet": 82}


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def validate_pairs(root, suites, reference):
    """Check identities before running any estimates. Never select references by score."""
    from experiments.data.input_digest import fingerprint

    manifest = read_csv(reference / "inputs.csv")
    inputs = {}
    for name in suites:
        folder = root / name
        paths = sorted(p for p in folder.glob("*.npz") if not p.name.startswith("."))
        hashes = {r["pair"]: r["sha256"] for r in manifest if r["suite"] == name}
        if len(hashes) != EXPECTED[name] or {p.stem for p in paths} != hashes.keys():
            raise ValueError(f"Expected {EXPECTED[name]} named NPZ pairs in {folder}, found "
                             f"{len(paths)}. See docs/EXPERIMENTS.md for input preparation.")
        mismatches = [p.stem for p in paths if fingerprint(p) != hashes[p.stem]]
        if mismatches:
            raise ValueError(f"{name}: {len(mismatches)} fingerprints differ from {reference.name} "
                             f"(first: {mismatches[0]}). Check --samples or use the individual "
                             "suite command in docs/EXPERIMENTS.md for other inputs.")
        inputs[name] = paths
    return inputs


def compare(rows, source):
    ref = {r["pair"]: r for r in read_csv(source) if r["variant"] == "full"}
    if len(rows) != len(ref) or {r["pair"] for r in rows} != ref.keys():
        raise ValueError(f"Missing or repeated pair in {source.stem}")
    errors = ("rre_deg", "rte", "rse")
    changed = []
    for row in rows:
        key = row["pair"]
        if (any(row[k] != ref[key][k] for k in ("success", "seed"))
                or any(not math.isclose(float(row[k]), float(ref[key][k]),
                                        abs_tol=1e-5, rel_tol=1e-5) for k in errors)):
            changed.append(key)
    summary = dict(suite=source.stem, successes=sum(int(r["success"]) for r in rows),
                   pairs=len(rows), differing_pairs=len(changed))
    for key in errors:
        summary["median_" + key] = median(float(row[key]) for row in rows)
    return summary, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    report = commands.add_parser("report", help="read saved records only, no datasets or GPU")
    report.add_argument("--out", type=Path, help="also export tables to a new directory")
    for task, suites in SUITES.items():
        sub = commands.add_parser(task, help="rerun " + ", ".join(suites))
        sub.add_argument("--pairs", type=Path, default=ROOT / ("object_pairs" if task == "objects" else "pairs"),
                         help="parent of the benchmark folders (trusted NPZ files only)")
        sub.add_argument("--out", type=Path, required=True, help="new output directory")
        sub.add_argument("--samples", choices=("paper", "rebuilt"), default="paper",
                         help="paper for archived samples, rebuilt for the Linux PLY rebuild")
        sub.add_argument("--workers", type=int, default=1)

    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error(f"Output already exists: {args.out}. Choose a new directory.")
    if args.task == "report":
        from experiments.analysis.paper_tables import report_tables
        report_tables(args.out)
        return

    if args.workers < 1:
        parser.error("--workers must be positive")
    from experiments.benchmarks.run_suite import evaluate

    ref = ROOT / ("reference" if args.samples == "paper" else "reference_linux")
    inputs = validate_pairs(args.pairs, SUITES[args.task], ref)
    args.out.mkdir(parents=True)
    print(f"Input fingerprints match {ref.name}. Writing to {args.out}.", flush=True)
    differences = 0
    with (args.out / "summary.csv").open("x", newline="") as handle:
        for i, (name, paths) in enumerate(inputs.items()):
            print(f"Running {name} on {len(paths)} pairs ...", flush=True)
            path = args.out / f"{name}.csv"
            evaluate(paths, name, ["full"], path, args.workers)
            summary, changed = compare(read_csv(path), ref / path.name)
            if i == 0:
                writer = csv.DictWriter(handle, fieldnames=["samples", *summary])
                writer.writeheader()
            writer.writerow(dict(samples=args.samples, **summary))
            handle.flush()
            print(f"{name}: {summary['successes']}/{len(paths)} successful, {len(changed)} differing rows.")
            if changed:
                differences += len(changed)
                print("Check pairs:", ", ".join(changed))
    if differences:
        sys.exit(f"{differences} differences from {ref.name}. See {args.out}.")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    for var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
