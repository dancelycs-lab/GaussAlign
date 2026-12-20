"""Pure NumPy I/O for binary 3DGS PLY files and benchmark pairs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


SH_C0 = 0.28209479177387814


@dataclass
class GaussianCloud:
    means: np.ndarray
    covariances: np.ndarray
    colors: np.ndarray
    opacities: np.ndarray
    scales: np.ndarray
    # Only used to audit synthetic benchmark correspondences. Registration code
    # never reads this field, so it cannot leak ground truth into an estimate.
    origin_ids: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.means)

    def subset(self, indices: np.ndarray) -> "GaussianCloud":
        return GaussianCloud(
            means=self.means[indices],
            covariances=self.covariances[indices],
            colors=self.colors[indices],
            opacities=self.opacities[indices],
            scales=self.scales[indices],
            origin_ids=None if self.origin_ids is None else self.origin_ids[indices],
        )


def _parse_binary_ply(path: Path) -> dict[str, np.ndarray]:
    _, vertices = _read_binary_ply(path)
    return {name: np.asarray(vertices[name], dtype=np.float32) for name in vertices.dtype.names}


def _read_binary_ply(path: Path) -> tuple[bytes, np.ndarray]:
    data = path.read_bytes()
    marker = b"end_header\n"
    end = data.find(marker)
    if end < 0:
        raise ValueError(f"{path} is not a valid LF-terminated binary PLY")
    header_end = end + len(marker)
    lines = data[:header_end].decode("ascii").splitlines()
    if len(lines) < 2 or lines[1] != "format binary_little_endian 1.0":
        raise ValueError("Only binary_little_endian PLY is supported")
    count = int(next(x for x in lines if x.startswith("element vertex ")).split()[-1])
    properties: list[tuple[str, str]] = []
    active_element = None
    for line in lines:
        fields = line.split()
        if fields[:1] == ["element"]:
            active_element = fields[1]
        elif fields[:1] == ["property"] and active_element == "vertex":
            if fields[1] not in {"float", "float32"}:
                raise ValueError(f"Unsupported vertex property type: {fields[1]}")
            properties.append((fields[2], "<f4"))
    dtype = np.dtype(properties)
    expected = header_end + count * dtype.itemsize
    if len(data) != expected:
        raise ValueError(f"Corrupt PLY size: expected {expected}, got {len(data)}")
    vertices = np.frombuffer(data, dtype=dtype, count=count, offset=header_end).copy()
    return data[:header_end], vertices


def _quaternion_wxyz_to_matrix(quaternions: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternions, dtype=np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    # scipy expects xyzw.
    return Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix().astype(np.float32)


def load_gaussian_ply(path: str | Path) -> GaussianCloud:
    props = _parse_binary_ply(Path(path))
    means = np.stack([props[k] for k in ("x", "y", "z")], axis=1)
    log_scales = np.stack([props[f"scale_{i}"] for i in range(3)], axis=1)
    scales = np.exp(np.clip(log_scales, -20, 10)).astype(np.float32)
    quaternions = np.stack([props[f"rot_{i}"] for i in range(4)], axis=1)
    rotations = _quaternion_wxyz_to_matrix(quaternions)
    covariances = rotations @ np.apply_along_axis(np.diag, 1, scales**2) @ np.transpose(rotations, (0, 2, 1))
    colors = 0.5 + SH_C0 * np.stack([props[f"f_dc_{i}"] for i in range(3)], axis=1)
    colors = np.clip(colors, 0, 1).astype(np.float32)
    logits = np.clip(props["opacity"], -30, 30)
    opacities = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    return GaussianCloud(
        means, covariances.astype(np.float32), colors, opacities, scales,
        np.arange(len(means), dtype=np.int64),
    )


def _sh_basis(directions: np.ndarray, degree: int) -> np.ndarray:
    """Real SH basis in the ordering used by the reference 3DGS renderer."""
    if degree not in {0, 1, 2, 3}:
        raise ValueError(f"SH rotation supports degrees 0--3, got {degree}")
    directions = np.asarray(directions, np.float64)
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    x, y, z = directions.T
    columns = [np.full(len(directions), SH_C0)]
    if degree >= 1:
        c1 = 0.4886025119029199
        columns.extend([-c1 * y, c1 * z, -c1 * x])
    if degree >= 2:
        c2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
              -1.0925484305920792, 0.5462742152960396]
        xx, yy, zz = x * x, y * y, z * z
        columns.extend([
            c2[0] * x * y,
            c2[1] * y * z,
            c2[2] * (2 * zz - xx - yy),
            c2[3] * x * z,
            c2[4] * (xx - yy),
        ])
    if degree >= 3:
        c3 = [0.5900435899266435, 2.890611442640554, 0.4570457994644658,
              0.3731763325901154, 0.4570457994644658, 1.445305721320277,
              0.5900435899266435]
        xx, yy, zz = x * x, y * y, z * z
        columns.extend([
            c3[0] * y * (3 * xx - yy),
            c3[1] * x * y * z,
            c3[2] * y * (4 * zz - xx - yy),
            c3[3] * z * (2 * zz - 3 * xx - 3 * yy),
            c3[4] * x * (4 * zz - xx - yy),
            c3[5] * z * (xx - yy),
            c3[6] * x * (xx - 3 * yy),
        ])
    return np.stack(columns, axis=1)


def _sh_rotation_operator(rotation: np.ndarray, degree: int) -> np.ndarray:
    count = max(64, 8 * (degree + 1) ** 2)
    indices = np.arange(count, dtype=np.float64) + 0.5
    z = 1 - 2 * indices / count
    radius = np.sqrt(np.maximum(0, 1 - z * z))
    phi = np.pi * (1 + np.sqrt(5.0)) * indices
    directions = np.stack([radius * np.cos(phi), radius * np.sin(phi), z], axis=1)
    basis_world = _sh_basis(directions, degree)
    # Active scene rotation: the lobe follows the Gaussian, hence
    # f_new(d) = f_old(R^T d).  Row-vector directions use d @ R.
    basis_rotated = _sh_basis(directions @ rotation, degree)
    return np.linalg.pinv(basis_world) @ basis_rotated


def transform_gaussian_ply(
    source_path: str | Path,
    output_path: str | Path,
    transform,
    rotate_sh: bool = True,
) -> None:
    """Bake a Sim(3) transform into a standard binary 3DGS PLY.

    All original properties and their order are preserved.  Means, normals,
    log-scales, quaternions, and degree-0--3 SH coefficients are transformed.
    """
    source_path = Path(source_path)
    output_path = Path(output_path)
    header, vertices = _read_binary_ply(source_path)
    names = set(vertices.dtype.names or ())
    required = {"x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}
    missing = required - names
    if missing:
        raise ValueError(f"missing standard 3DGS properties: {sorted(missing)}")

    means = np.stack([vertices[key] for key in ("x", "y", "z")], axis=1)
    means = transform.apply(means)
    for column, key in enumerate(("x", "y", "z")):
        vertices[key] = means[:, column]

    if {"nx", "ny", "nz"}.issubset(names):
        normals = np.stack([vertices[key] for key in ("nx", "ny", "nz")], axis=1)
        normals = normals @ transform.rotation.T
        for column, key in enumerate(("nx", "ny", "nz")):
            vertices[key] = normals[:, column]

    log_scale = np.log(max(float(transform.scale), 1e-12))
    for key in ("scale_0", "scale_1", "scale_2"):
        vertices[key] = vertices[key] + log_scale

    local_wxyz = np.stack([vertices[f"rot_{index}"] for index in range(4)], axis=1).astype(np.float64)
    local_wxyz /= np.maximum(np.linalg.norm(local_wxyz, axis=1, keepdims=True), 1e-12)
    local_rotation = Rotation.from_quat(local_wxyz[:, [1, 2, 3, 0]])
    global_rotation = Rotation.from_matrix(np.asarray(transform.rotation, np.float64))
    new_xyzw = (global_rotation * local_rotation).as_quat()
    new_wxyz = new_xyzw[:, [3, 0, 1, 2]]
    for column in range(4):
        vertices[f"rot_{column}"] = new_wxyz[:, column]

    rest_names = sorted(
        (name for name in names if name.startswith("f_rest_")),
        key=lambda name: int(name.rsplit("_", 1)[1]),
    )
    dc_names = [f"f_dc_{index}" for index in range(3)]
    if rotate_sh and rest_names and all(name in names for name in dc_names):
        if len(rest_names) % 3:
            raise ValueError("f_rest property count is not divisible by three color channels")
        coefficients_per_channel = len(rest_names) // 3 + 1
        degree = int(round(np.sqrt(coefficients_per_channel) - 1))
        if (degree + 1) ** 2 != coefficients_per_channel:
            raise ValueError(f"unsupported SH layout with {coefficients_per_channel} coefficients/channel")
        coefficients = np.empty((len(vertices), 3, coefficients_per_channel), dtype=np.float64)
        for channel, name in enumerate(dc_names):
            coefficients[:, channel, 0] = vertices[name]
        rest = np.stack([vertices[name] for name in rest_names], axis=1)
        coefficients[:, :, 1:] = rest.reshape(len(vertices), 3, -1)
        operator = _sh_rotation_operator(np.asarray(transform.rotation, np.float64), degree)
        rotated = coefficients @ operator.T
        for channel, name in enumerate(dc_names):
            vertices[name] = rotated[:, channel, 0]
        rotated_rest = rotated[:, :, 1:].reshape(len(vertices), -1)
        for column, name in enumerate(rest_names):
            vertices[name] = rotated_rest[:, column]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        handle.write(header)
        handle.write(vertices.tobytes())


def save_pair(path: str | Path, source: GaussianCloud, target: GaussianCloud, transform, metadata: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        source_means=source.means,
        source_covariances=source.covariances,
        source_colors=source.colors,
        source_opacities=source.opacities,
        source_scales=source.scales,
        target_means=target.means,
        target_covariances=target.covariances,
        target_colors=target.colors,
        target_opacities=target.opacities,
        target_scales=target.scales,
        source_origin_ids=(source.origin_ids if source.origin_ids is not None else np.full(len(source), -1)),
        target_origin_ids=(target.origin_ids if target.origin_ids is not None else np.full(len(target), -1)),
        gt_scale=np.float64(transform.scale),
        gt_rotation=transform.rotation,
        gt_translation=transform.translation,
        metadata=np.asarray(metadata, dtype=object),
    )


def load_pair(path: str | Path):
    from .geometry import Sim3

    data = np.load(path, allow_pickle=True)
    source = GaussianCloud(
        data["source_means"], data["source_covariances"], data["source_colors"],
        data["source_opacities"], data["source_scales"],
        data["source_origin_ids"] if "source_origin_ids" in data else None,
    )
    target = GaussianCloud(
        data["target_means"], data["target_covariances"], data["target_colors"],
        data["target_opacities"], data["target_scales"],
        data["target_origin_ids"] if "target_origin_ids" in data else None,
    )
    transform = Sim3(float(data["gt_scale"]), data["gt_rotation"], data["gt_translation"])
    return source, target, transform, data["metadata"].item()
