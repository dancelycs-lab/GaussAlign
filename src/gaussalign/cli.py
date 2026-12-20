"""Command-line interface for viewer-ready 3DGS Sim(3) alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io import load_gaussian_ply, transform_gaussian_ply
from .registration import register_gaussian_aware


def main() -> None:
    parser = argparse.ArgumentParser(prog="gaussalign")
    parser.add_argument("target", type=Path, help="reference 3DGS binary PLY")
    parser.add_argument("source", type=Path, help="3DGS binary PLY to align")
    parser.add_argument("--out", type=Path, default=Path("gaussalign_output"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-rotate-sh", action="store_true")
    args = parser.parse_args()

    target = load_gaussian_ply(args.target)
    source = load_gaussian_ply(args.source)
    estimate, info = register_gaussian_aware(source, target, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    aligned_path = args.out / "source_aligned.ply"
    transform_gaussian_ply(args.source, aligned_path, estimate, rotate_sh=not args.no_rotate_sh)
    report = {
        "target": str(args.target.resolve()),
        "source": str(args.source.resolve()),
        "aligned_ply": str(aligned_path.resolve()),
        "scale": estimate.scale,
        "rotation": estimate.rotation.tolist(),
        "translation": estimate.translation.tolist(),
        "matrix": estimate.matrix().tolist(),
        **info,
    }
    (args.out / "transform.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
