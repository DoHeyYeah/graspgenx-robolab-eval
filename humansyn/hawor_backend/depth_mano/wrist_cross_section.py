"""Beta-dependent MANO wrist cross-sections and surface-to-center offsets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


HAND_ALIGN_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIRS = {
    "right": HAND_ALIGN_ROOT / "_DATA/data/mano",
    "left": HAND_ALIGN_ROOT / "_DATA/data_left/mano_left",
}
MCP_JOINT_INDICES = np.array([1, 4, 7, 10, 13], dtype=np.int32)


@dataclass(frozen=True)
class WristCrossSection:
    """Canonical wrist section through MANO joint 0 for one beta vector."""

    beta: np.ndarray
    points: np.ndarray
    normal: np.ndarray
    average_diameter_m: float

    @property
    def average_radius_m(self) -> float:
        return self.average_diameter_m / 2.0


def axis_angle_to_matrix(rotation: np.ndarray) -> np.ndarray:
    """Convert one axis-angle rotation to a right-handed 3x3 matrix."""
    vector = np.asarray(rotation, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("axis-angle rotation must be finite with shape (3,)")
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = vector / angle
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return (
        np.eye(3)
        + np.sin(angle) * skew
        + (1.0 - np.cos(angle)) * (skew @ skew)
    )


def mesh_plane_cross_section(
    vertices: np.ndarray,
    faces: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
    *,
    tolerance: float = 1e-8,
) -> np.ndarray:
    """Intersect a triangular mesh with a plane and return unique section points."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    origin = np.asarray(origin, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (V,3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (F,3)")
    if origin.shape != (3,) or normal.shape != (3,):
        raise ValueError("plane origin and normal must have shape (3,)")
    normal_norm = float(np.linalg.norm(normal))
    if not np.isfinite(normal_norm) or normal_norm < tolerance:
        raise ValueError("plane normal is degenerate")
    normal = normal / normal_norm
    signed = (vertices - origin) @ normal
    edges = np.concatenate(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0
    )
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    points = []
    for first, second in edges:
        d_first = float(signed[first])
        d_second = float(signed[second])
        if abs(d_first) <= tolerance and abs(d_second) <= tolerance:
            points.extend((vertices[first], vertices[second]))
        elif abs(d_first) <= tolerance:
            points.append(vertices[first])
        elif abs(d_second) <= tolerance:
            points.append(vertices[second])
        elif d_first * d_second < 0.0:
            fraction = d_first / (d_first - d_second)
            points.append(vertices[first] + fraction * (vertices[second] - vertices[first]))
    if len(points) < 8:
        raise ValueError("wrist plane produced fewer than 8 section points")
    return np.unique(np.round(np.asarray(points), decimals=9), axis=0)


def average_section_diameter(
    points_relative_to_center: np.ndarray,
    normal: np.ndarray,
    *,
    direction_samples: int = 360,
) -> float:
    """Average the section width over uniformly sampled in-plane directions."""
    points = np.asarray(points_relative_to_center, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("section points must have shape (N,3), N>=3")
    if direction_samples < 8:
        raise ValueError("direction_samples must be at least 8")
    normal = normal / np.linalg.norm(normal)
    basis_u = np.array([1.0, 0.0, 0.0])
    basis_u -= normal * float(basis_u @ normal)
    if np.linalg.norm(basis_u) < 0.1:
        basis_u = np.array([0.0, 1.0, 0.0])
        basis_u -= normal * float(basis_u @ normal)
    basis_u /= np.linalg.norm(basis_u)
    basis_v = np.cross(normal, basis_u)
    section_2d = np.column_stack((points @ basis_u, points @ basis_v))
    angles = np.linspace(0.0, np.pi, direction_samples, endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    projections = section_2d @ directions.T
    widths = projections.max(axis=0) - projections.min(axis=0)
    diameter = float(np.mean(widths))
    if not np.isfinite(diameter) or diameter <= 0.0:
        raise ValueError("computed wrist diameter is invalid")
    return diameter


def _load_mano_layer(side: str, model_dir: Path | None = None):
    if side not in DEFAULT_MODEL_DIRS:
        raise ValueError("side must be left or right")
    import smplx

    resolved = (DEFAULT_MODEL_DIRS[side] if model_dir is None else model_dir).resolve()
    expected = resolved / ("MANO_RIGHT.pkl" if side == "right" else "MANO_LEFT.pkl")
    if not expected.is_file():
        raise FileNotFoundError("MANO model not found: {}".format(expected))
    layer = smplx.MANOLayer(
        str(resolved),
        is_rhand=side == "right",
        use_pca=False,
        flat_hand_mean=False,
    )
    if side == "left":
        import torch

        with torch.no_grad():
            layer.shapedirs[:, 0, :] *= -1
    return layer


def wrist_cross_sections_from_betas(
    betas: np.ndarray,
    *,
    side: str = "right",
    model_dir: Path | None = None,
    direction_samples: int = 360,
) -> list[WristCrossSection]:
    """Evaluate the joint-0 cross-section and mean diameter for every beta."""
    import torch

    beta_array = np.asarray(betas, dtype=np.float32)
    if beta_array.ndim == 1:
        beta_array = beta_array[None]
    if beta_array.ndim != 2 or beta_array.shape[1] != 10:
        raise ValueError("betas must have shape (10,) or (T,10)")
    if not np.isfinite(beta_array).all():
        raise ValueError("betas contain NaN or Inf")
    layer = _load_mano_layer(side, model_dir)
    count = len(beta_array)
    identity = torch.eye(3, dtype=torch.float32)
    with torch.no_grad():
        output = layer(
            global_orient=identity.reshape(1, 1, 3, 3).expand(count, 1, 3, 3),
            hand_pose=identity.reshape(1, 1, 3, 3).expand(count, 15, 3, 3),
            betas=torch.from_numpy(beta_array),
            transl=torch.zeros((count, 3), dtype=torch.float32),
            pose2rot=False,
        )
    vertices = output.vertices.detach().cpu().numpy()
    joints = output.joints.detach().cpu().numpy()
    faces = np.asarray(layer.faces, dtype=np.int64)
    sections = []
    for index in range(count):
        origin = joints[index, 0]
        normal = joints[index, MCP_JOINT_INDICES].mean(axis=0) - origin
        normal = normal / np.linalg.norm(normal)
        points = mesh_plane_cross_section(
            vertices[index], faces, origin, normal
        )
        relative = points - origin
        diameter = average_section_diameter(
            relative, normal, direction_samples=direction_samples
        )
        sections.append(
            WristCrossSection(
                beta=beta_array[index].copy(),
                points=relative.astype(np.float32),
                normal=normal.astype(np.float32),
                average_diameter_m=diameter,
            )
        )
    return sections


def wrist_cross_section_from_beta(
    beta: np.ndarray,
    *,
    side: str = "right",
    model_dir: Path | None = None,
    direction_samples: int = 360,
) -> WristCrossSection:
    """Return the joint-0 section and average diameter for one beta vector."""
    return wrist_cross_sections_from_betas(
        beta,
        side=side,
        model_dir=model_dir,
        direction_samples=direction_samples,
    )[0]


def mean_radius_center_offset(
    section: WristCrossSection,
    root_rotation: np.ndarray,
    wrist_pixel_uv: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    """Move a visible wrist surface point to joint 0 along its camera ray.

    Keeping the offset collinear with the observation ray preserves the wrist
    pixel after surface-to-center compensation. The root rotation remains in
    the API because archived callers provide it; validate it even though
    ray-aligned compensation does not depend on wrist-plane orientation.
    """
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    pixel = np.asarray(wrist_pixel_uv, dtype=np.float64)
    if intrinsics.shape != (3, 3) or pixel.shape != (2,):
        raise ValueError("intrinsics/pixel shapes must be (3,3)/(2,)")
    ray = np.linalg.inv(intrinsics) @ np.array([pixel[0], pixel[1], 1.0])
    ray /= np.linalg.norm(ray)
    axis_angle_to_matrix(root_rotation)
    return section.average_radius_m * ray

