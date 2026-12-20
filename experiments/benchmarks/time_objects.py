"""Single-core CPU timings for the independent object pairs and GSA validation."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

from gaussalign.geometry import registration_errors
from gaussalign.io import load_pair
from gaussalign.registration import (
    register_fpfh_ransac, register_gaussian_aware, register_geometry_ransac, register_icp,
)

STAGES = ("descriptor_seconds", "matching_seconds", "coarse_seconds", "refinement_seconds")
METHODS = {
    "single": lambda a, b, seed: register_gaussian_aware(a, b, seed=seed, multiscale_ensemble=False),
    "full": lambda a, b, seed: register_gaussian_aware(a, b, seed=seed),
    "icp": lambda a, b, seed: register_icp(a, b),
    "geometry_ransac": lambda a, b, seed: register_geometry_ransac(a, b, seed=seed),
    "fpfh_ransac": lambda a, b, seed: register_fpfh_ransac(a, b, seed=seed),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["independent", "gsa"])
    parser.add_argument("pairs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    paths = sorted(p for p in args.pairs.glob("*.npz") if not p.name.startswith("."))
    expected = 20 if args.suite == "independent" else 13
    if len(paths) != expected:
        parser.error(f"Expected {expected} pairs")
    samples = [(p.stem, *load_pair(p)) for p in paths]
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("pair", "seed", "method", "source_n", "target_n",
                                "runtime_seconds", *STAGES, "rre_deg", "rte", "rse_percent", "success"))
        writer.writeheader()
        for method, fn in METHODS.items():
            if args.suite == "gsa" and method != "full":
                continue
            _, src, tgt, _, meta = samples[0]
            fn(src, tgt, int(meta["seed"]))
            for pair, src, tgt, truth, meta in samples:
                seed = int(meta["seed"])
                start = perf_counter()
                pose, info = fn(src, tgt, seed)
                elapsed = perf_counter() - start
                error = registration_errors(pose, truth, float(meta["scene_extent"]))
                ok = error["rre_deg"] < 5 and error["rte"] < .05 and error["rse_percent"] < 5
                stages = {k: info[k] for k in STAGES} if method == "single" else {}
                writer.writerow(dict(pair=pair, seed=seed, method=method, source_n=len(src), target_n=len(tgt),
                                     runtime_seconds=elapsed, **stages, **error, success=int(ok)))
                stream.flush()
            print(method, len(samples), flush=True)


if __name__ == "__main__":
    main()
