#!/usr/bin/env python3
"""Evaluate optional third-party 3DGS registrars on saved GaussAlign pairs.

This file contains only a thin adapter and never vendors third-party source.
Install the requested package separately in the evaluation environment.  The
result CSV records package version and all method diagnostics so that reported
external numbers remain distinguishable from GaussAlign's own implementation.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from gaussalign.geometry import Sim3, registration_errors
from gaussalign.io import GaussianCloud, load_pair


def _as_splatreg(cloud: GaussianCloud, device: str):
    import torch
    from splatreg.core.types import Gaussians

    eigenvalues, eigenvectors = np.linalg.eigh(cloud.covariances.astype(np.float64))
    eigenvalues = np.maximum(eigenvalues, 1e-16)
    # eigh stores eigenvectors in columns.  Enforce proper rotations before
    # converting xyzw (SciPy) to the wxyz convention used by splatreg.
    negative = np.linalg.det(eigenvectors) < 0
    eigenvectors[negative, :, 0] *= -1
    xyzw = Rotation.from_matrix(eigenvectors).as_quat()
    wxyz = xyzw[:, [3, 0, 1, 2]]
    dtype = torch.float32
    return Gaussians(
        means=torch.as_tensor(cloud.means, dtype=dtype, device=device),
        quats=torch.as_tensor(wxyz, dtype=dtype, device=device),
        scales=torch.as_tensor(np.sqrt(eigenvalues), dtype=dtype, device=device),
        opacities=torch.as_tensor(cloud.opacities, dtype=dtype, device=device),
        colors=torch.as_tensor(cloud.colors, dtype=dtype, device=device),
    )


def _from_splatreg(result) -> Sim3:
    matrix = result.T.detach().cpu().numpy().astype(np.float64)
    scale = float(result.scale)
    raw_rotation = matrix[:3, :3] / max(scale, 1e-12)
    u, _, vt = np.linalg.svd(raw_rotation)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return Sim3(scale, rotation, matrix[:3, 3])


def run_splatreg(source: GaussianCloud, target: GaussianCloud, mode: str, device: str):
    import splatreg
    from splatreg.api import register

    target_gs = _as_splatreg(target, device)
    source_gs = _as_splatreg(source, device)
    started = time.perf_counter()
    result = register(
        target_gs,
        source_gs,
        init=mode,
        transform="sim3",
        quality="low",
    )
    elapsed = time.perf_counter() - started
    info = result.info or {}
    return _from_splatreg(result), {
        "runtime_seconds": elapsed,
        "converged": int(bool(result.converged)),
        "ambiguous": int(bool(info.get("ambiguous", False))),
        "confidence": float(info.get("confidence", np.nan)),
        "external_package": "splatreg",
        "external_version": getattr(splatreg, "__version__", "unknown"),
        "external_mode": mode,
    }


