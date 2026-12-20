"""Build Tables IV-X from the archived trials. No model or scene data are loaded."""
import csv
import math
from pathlib import Path
from statistics import mean, median

from experiments.analysis import overlap_analysis, summarize_timings
from experiments.analysis.paired_sweep import load
from experiments.benchmarks.run_suite import SWEEP

ROOT = Path(__file__).resolve().parents[2] / "reference"


def read(name):
    with (ROOT / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def group(rows, pairs, **criteria):
    selected = [r for r in rows if all(r[k] == v for k, v in criteria.items())]
    if len(selected) != len(pairs) or {r["pair"] for r in selected} != pairs:
        raise ValueError(f"Missing or duplicated trials for {criteria}")
    return selected


def scores(rows, *, scannet=False, pose=False):
    """Recompute decisions from unrounded errors. RSE is a fraction only on ScanNet."""
    fields = ("rre_deg", "rte", "rse" if scannet else "rse_percent")
    if pose:
        fields = tuple("official_" + k for k in fields)
    success = "source_threshold_success" if pose else "success"
    thresholds = (15, .3, .2) if scannet else (5, .05, 5)
    errors = []
    for row in rows:
        values = [float(row[key]) for key in fields]
        passed = all(v < limit for v, limit in zip(values, thresholds))
        if not all(math.isfinite(v) and v >= 0 for v in values) or passed != int(row[success]):
            raise ValueError(f"Inconsistent errors for {row['pair']}")
        errors.append(values)
    wins = sum(int(r[success]) for r in rows)
    r, t, s = map(median, zip(*errors))
    return dict(joint=f"{wins}/{len(rows)}", rre_deg=f"{r:.3f}",
                rte=f"{t:.4f}" if scannet else f"{t:.5f}",
                rse=f"{s:.4f}" if scannet else f"{s:.3f}")


def objects(pairs, by_scene):
    records = read("independent_timings") + read("independent_splatreg")
    for scene in (("lego", "robot") if by_scene else ("all",)):
        keys = {p for p in pairs if scene == "all" or p.startswith(scene + "_")}
        for name in ("icp", "geometry_ransac", "fpfh_ransac", "splatreg_features", "full"):
            data = group(records, pairs, method=name)
            selected = [r for r in data if r["pair"] in keys]
            seconds = mean(float(r["runtime_seconds"]) for r in selected)
            yield dict(scene=scene, method=name, **scores(selected), mean_s=f"{seconds:.3f}")


def indoor(pairs):
    # Accuracy comes from the original estimates. A second run supplies only the times.
    for timing in summarize_timings.summarize(read("timings")):
        name = timing["method"]
        source = "original" if name in ("icp", "geometry_ransac", "fpfh_ransac", "ours") else name
        data = group(read(source), pairs, method=name)
        yield dict(method=name, **scores(data, scannet=True, pose=True), mean_s=timing["time_table_s"])


def ablations(pairs):
    scans = read("components")
    objects = read("object_components")
    controls = read("selection_controls")
    variants = ("center_only", "no_rgb_desc", "no_opacity_desc", "no_shape_desc",
                "no_graph", "no_vote", "spatial_refit", "xyz_bank", "single",
                "four_ungated", "five_ungated", "full")
    for name in variants:
        result = {"method": name}
        for suite in ("independent", "stress", "gsa"):
            if name in ("four_ungated", "five_ungated", "full"):
                data = group(controls, pairs[suite], suite=suite, method=name)
            elif name in ("center_only", "xyz_bank") or (suite == "gsa" and name != "single"):
                result[suite] = "-"
                continue
            else:
                data = group(objects, pairs[suite], suite=suite, method=name)
            result[suite] = scores(data)["joint"]

        # Only the five-candidate control was evaluated on ScanNet.
        if name == "four_ungated":
            result["scannet"] = "-"
        else:
            method = "ungated" if name == "five_ungated" else name
            data = group(scans, pairs["scannet"], method=method)
            result["scannet"] = scores(data, scannet=True, pose=True)["joint"]
        yield result


def matching(pairs):
    sweep = load(ROOT / "scannet_sensitivity.csv", 82, ["full", *SWEEP])
    for variant in ("rgb_low", "full", "rgb_high"):
        rows = group(read("matching"), pairs, variant=variant)
        fractions = {}
        for label in ("raw", "kept"):
            values = [int(r[label + "_within"]) / int(r[label]) for r in rows]
            fractions[label + "_pct"] = f"{100 * median(values):.2f}"
        wins = sum(int(r["success"]) for r in sweep[variant].values())
        yield dict(rgb=rows[0]["rgb"], **fractions, joint=f"{wins}/{len(rows)}")


def density(pairs):
    for variant, divisor in (("full", "1"), ("half", "2"), ("quarter", "4")):
        support = group(read("density"), pairs, divisor=divisor)
        estimates = group(read("independent"), pairs, variant=variant)
        stats = scores([dict(r, rse_percent=r["rse"]) for r in estimates])
        ratio = median(float(r["radius_ratio"]) for r in support)
        fraction = median(float(r["inlier_fraction"]) for r in support)
        yield dict(source_n=estimates[0]["source_n"], radius_ratio=f"{ratio:.2f}",
                   inlier_pct=f"{100 * fraction:.1f}", rre_deg=stats["rre_deg"], joint=stats["joint"])


def tables():
    manifest = read("inputs")
    pairs = {}
    for suite, count in (("independent", 20), ("stress", 30), ("gsa", 13), ("scannet", 82)):
        pairs[suite] = {r["pair"] for r in manifest if r["suite"] == suite}
        if len(pairs[suite]) != count:
            raise ValueError(f"Invalid {suite} input manifest")
    return {
        "IV": list(objects(pairs["independent"], False)),
        "V": list(objects(pairs["independent"], True)),
        "VI": list(indoor(pairs["scannet"])),
        "VII": list(ablations(pairs)),
        "VIII": list(matching(pairs["scannet"])),
        "IX": list(density(pairs["independent"])),
        "X": list(overlap_analysis.analyze(ROOT)),
    }


def report_tables(out):
    results = tables()
    print("Archived results only. RSE is in percent for IV/V and fractional for VI.")
    print("SplatReg API times are separate measurements. See docs/TABLES.md.")
    print("VII: a dash denotes an untested configuration. See docs/TABLES.md.")
    for number, rows in results.items():
        print(f"\nTable {number}")
        # Limit the console to the paper columns. Keep the full diagnostic CSV.
        keys = list(rows[0])[:7] if number == "X" else list(rows[0])
        columns = [keys, *[[str(row[k]) for k in keys] for row in rows]]
        widths = [max(map(len, values)) for values in zip(*columns)]
        for row in columns:
            print("  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip())
    if out:
        out.mkdir(parents=True)
        for number, rows in results.items():
            with (out / f"table_{number}.csv").open("x", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
