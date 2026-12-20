#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from gaussalign.benchmark import make_pair
from gaussalign.io import load_gaussian_ply, save_pair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", default="data/benchmark")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text())
    root = config_path.parent.parent
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    settings = config["benchmark"]
    for scene, relative_path in settings["scenes"].items():
        ply_path = (root / relative_path).resolve()
        print(f"loading {scene}: {ply_path}")
        cloud = load_gaussian_ply(ply_path)
        for overlap in settings["overlaps"]:
            for seed in settings["seeds"]:
                source, target, truth, metadata = make_pair(
                    cloud, int(seed), float(overlap), int(settings["max_points"]),
                    float(settings["outlier_ratio"]), float(settings["position_noise_ratio"]),
                    float(settings["attribute_noise"]), float(settings["max_rotation_deg"]),
                    tuple(settings["scale_range"]),
                )
                metadata["scene"] = scene
                name = f"{scene}_o{int(100 * overlap):02d}_s{seed}.npz"
                save_pair(output / name, source, target, truth, metadata)
                manifest.append({"file": name, **metadata})
                print(f"wrote {name}: {len(source)} -> {len(target)}")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
