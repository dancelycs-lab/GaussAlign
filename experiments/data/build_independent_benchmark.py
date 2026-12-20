#!/usr/bin/env python3
"""Build registration pairs from independently trained 3DGS submaps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gaussalign.benchmark import make_cross_model_pair
from gaussalign.io import load_gaussian_ply, save_pair


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("models/robot_source/point_cloud.ply"))
    parser.add_argument("--target", type=Path, default=Path("models/robot_target/point_cloud.ply"))
    parser.add_argument("--out", type=Path, default=Path("data/independent_benchmark"))
    parser.add_argument("--max-points", type=int, default=4000)
    parser.add_argument("--overlaps", type=float, nargs="+", default=(0.3, 0.5, 0.7))
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 23, 37, 51, 79))
    parser.add_argument("--scene", default="robot_independent")
    args = parser.parse_args()
    source = load_gaussian_ply(args.source)
    target = load_gaussian_ply(args.target)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for overlap in args.overlaps:
        for seed in args.seeds:
            s, t, truth, metadata = make_cross_model_pair(
                source, target, seed=seed, overlap=overlap, max_points=args.max_points
            )
            metadata["scene"] = args.scene
            name = f"{args.scene}_o{int(overlap * 100)}_s{seed}"
            save_pair(args.out / f"{name}.npz", s, t, truth, metadata)
            manifest.append({"pair": name, **metadata})
            print(f"wrote {name}: {len(s)} -> {len(t)}")
    (args.out / f"{args.scene}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
