#!/usr/bin/env python3
"""Run and fully serialize the official 82-pair ScanNet-GSReg evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import yaml

from gaussalign.geometry import Sim3, registration_errors
from gaussalign.io import load_pair
from gaussalign.registration import (
    register_fpfh_ransac,
    register_gaussian_aware,
    register_geometry_ransac,
    register_icp,
)


def run_method(name, source, target, seed):
    if name == "icp":
        return register_icp(source, target)
    if name == "geometry_ransac":
        return register_geometry_ransac(source, target, seed=seed)
    if name == "fpfh_ransac":
        return register_fpfh_ransac(source, target, seed=seed)
    if name == "ours":
        return register_gaussian_aware(source, target, seed=seed)
    raise ValueError(f"unknown method: {name}")


def source_decompose(transform: Sim3) -> tuple[np.ndarray, np.ndarray, float]:
    # Matches GaussReg's get_rotation_translation_from_transform_w_scale:
    # matrix translation is divided by the isotropic scale for RTE.
    return transform.rotation, transform.translation / transform.scale, transform.scale


def official_errors(estimate: Sim3, truth: Sim3) -> dict[str, float]:
    er, et, es = source_decompose(estimate)
    gr, gt, gs = source_decompose(truth)
    cosine = np.clip((np.trace(er.T @ gr) - 1.0) / 2.0, -1.0, 1.0)
    return {
        "official_rre_deg": float(np.degrees(np.arccos(cosine))),
        "official_rte": float(np.linalg.norm(gt - et) / max(np.linalg.norm(gt), 1e-12)),
        "official_rse": float(abs(gs - es) / max(abs(gs), 1e-12)),
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def wilson(successes: int, total: int) -> list[float]:
    if total == 0:
        return [float("nan"), float("nan")]
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    # Numerical roundoff can produce -3e-18 for a zero-success lower bound.
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def bootstrap_ci(values: list[float], statistic, seed: int = 20260830) -> list[float]:
    array = np.asarray(values, np.float64)
    if not len(array):
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(10000, len(array)))
    samples = statistic(array[indices], axis=1)
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def summarize(rows: list[dict], methods: list[str]) -> list[dict]:
    summaries = []
    for method in methods:
        subset = [row for row in rows if row["method"] == method]
        valid = [row for row in subset if not row.get("error")]
        item: dict[str, object] = {
            "method": method,
            "pairs": len(subset),
            "completed_pairs": len(valid),
            "return_rate": len(valid) / max(len(subset), 1),
            "strict_successes": int(sum(int(row.get("strict_success", 0)) for row in subset)),
            "source_threshold_successes": int(sum(int(row.get("source_threshold_success", 0)) for row in subset)),
        }
        item["strict_success_rate"] = item["strict_successes"] / max(len(subset), 1)
        item["strict_success_wilson95"] = wilson(int(item["strict_successes"]), len(subset))
        item["source_threshold_success_rate"] = item["source_threshold_successes"] / max(len(subset), 1)
        item["source_threshold_wilson95"] = wilson(int(item["source_threshold_successes"]), len(subset))
        for field in (
            "official_rre_deg", "official_rte", "official_rse",
            "rre_deg", "rte", "rse_percent", "runtime_seconds",
        ):
            values = [float(row[field]) for row in valid]
            item[f"mean_{field}"] = float(np.mean(values)) if values else None
            item[f"median_{field}"] = float(np.median(values)) if values else None
            item[f"std_{field}"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            item[f"p90_{field}"] = float(np.quantile(values, 0.9)) if values else None
            item[f"mean_{field}_bootstrap95"] = bootstrap_ci(values, np.mean) if values else None
            item[f"median_{field}_bootstrap95"] = bootstrap_ci(values, np.median) if values else None
        summaries.append(item)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    methods = list(config["methods"])
    thresholds = config["evaluation"]
    # macOS may create AppleDouble sidecars (``._name.npz``) on exFAT volumes.
    # They are filesystem metadata, not NumPy archives, and must never count as
    # benchmark pairs.
    files = sorted(path for path in args.data.glob("*.npz") if not path.name.startswith("._"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"no benchmark pairs under {args.data}")
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "per_pair.csv"
    rows: list[dict] = []
    if args.resume and csv_path.is_file():
        with csv_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    completed = {(row["pair"], row["method"]) for row in rows}

    run_manifest = {
        "schema_version": 1,
        "protocol": "official ScanNet-GSReg 82-scene held-out test",
        "data": str(args.data),
        "config": str(args.config),
        "methods": methods,
        "pairs": len(files),
        "thresholds": thresholds,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "metric_notes": {
            "official": "GaussReg RRE/RTE/RSE decomposition and relative normalization",
            "strict": "GaussAlign joint RRE<5deg, extent-normalized RTE<0.05, RSE<5%",
            "source_threshold": "joint RRE<15deg, official RTE<0.3, official RSE<0.2; not relabeled as published RR",
        },
    }
    (args.out / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")

    for pair_index, path in enumerate(files, 1):
        source, target, truth, metadata = load_pair(path)
        for method in methods:
            if (path.stem, method) in completed:
                continue
            started = time.perf_counter()
            try:
                estimate, diagnostics = run_method(method, source, target, int(metadata["seed"]))
                elapsed = time.perf_counter() - started
                diagnostics.setdefault("runtime_seconds", elapsed)
                local = registration_errors(estimate, truth, float(metadata["scene_extent"]))
                official = official_errors(estimate, truth)
                strict = (
                    local["rre_deg"] < thresholds["strict_rotation_deg"]
                    and local["rte"] < thresholds["strict_translation_extent"]
                    and local["rse_percent"] < thresholds["strict_scale_percent"]
                )
                source_success = (
                    official["official_rre_deg"] < thresholds["source_rotation_deg"]
                    and official["official_rte"] < thresholds["source_relative_translation"]
                    and official["official_rse"] < thresholds["source_relative_scale"]
                )
                row = {
                    "pair": path.stem, "scene": metadata["scene"],
                    "overlap": metadata["measured_overlap"], "seed": metadata["seed"],
                    "method": method, **official, **local,
                    "strict_success": int(strict),
                    "source_threshold_success": int(source_success),
                    **diagnostics,
                    "estimated_scale": float(estimate.scale),
                    "estimated_rotation": json.dumps(np.asarray(estimate.rotation).tolist(), separators=(",", ":")),
                    "estimated_translation": json.dumps(np.asarray(estimate.translation).tolist(), separators=(",", ":")),
                    "error": "",
                }
            except Exception as exc:
                row = {
                    "pair": path.stem, "scene": metadata["scene"],
                    "overlap": metadata["measured_overlap"], "seed": metadata["seed"],
                    "method": method, "strict_success": 0, "source_threshold_success": 0,
                    "runtime_seconds": time.perf_counter() - started,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            rows.append(row)
            completed.add((path.stem, method))
            write_rows(csv_path, rows)
            print(f"[{pair_index:02d}/{len(files)}] {json.dumps(row)}", flush=True)

    summaries = summarize(rows, methods)
    (args.out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
