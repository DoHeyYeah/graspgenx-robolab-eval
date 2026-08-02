"""MANO reconstruction and the welded wrist-to-forearm extension."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
MANO_MODELS = {
    "left": REPO_ROOT / "thirdpairty" / "checkpoints" / "mano" / "MANO_LEFT.pkl",
    "right": REPO_ROOT / "thirdpairty" / "checkpoints" / "mano" / "MANO_RIGHT.pkl",
}


def _restore_chumpy_numpy_aliases() -> None:
    """Provide removed NumPy aliases required while unpickling legacy MANO data."""
    aliases = {
        "bool": np.bool_,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": str,
        "str": str,
    }
    for name, value in aliases.items():
        if name not in np.__dict__:
            setattr(np, name, value)


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < 1e-10:
        raise ValueError("cannot normalize a zero-length vector")
    return vector / norm


def reconstruct_mano(params: np.lib.npyio.NpzFile, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return camera-space vertices, OpenPose-order joints, and faces."""
    _restore_chumpy_numpy_aliases()
    import smplx
    from smplx.lbs import batch_rodrigues
    from smplx.vertex_ids import vertex_ids
    import torch

    shapes = {"pose": (3,), "theta": (45,), "beta": (10,), "translation": (3,)}
    values = {}
    for name, shape in shapes.items():
        values[name] = np.asarray(params[name], dtype=np.float32)
        if values[name].shape != shape or not np.isfinite(values[name]).all():
            raise ValueError(f"{name} must be finite with shape {shape}")

    layer = smplx.MANOLayer(
        str(MANO_MODELS[side].resolve()),
        is_rhand=side == "right",
        use_pca=False,
        flat_hand_mean=False,
    )
    root_rotation = batch_rodrigues(torch.from_numpy(values["pose"].reshape(-1, 3))).reshape(1, 1, 3, 3)
    hand_rotation = batch_rodrigues(torch.from_numpy(values["theta"].reshape(-1, 3))).reshape(1, 15, 3, 3)
    with torch.no_grad():
        result = layer(
            global_orient=root_rotation,
            hand_pose=hand_rotation,
            betas=torch.from_numpy(values["beta"][None]),
            transl=torch.from_numpy(values["translation"][None]),
            pose2rot=False,
        )
    vertices = result.vertices[0].cpu().numpy()
    joints = result.joints[0].cpu().numpy()
    tips = vertices[np.asarray(list(vertex_ids["mano"].values()))]
    joints = np.concatenate((joints, tips), axis=0)[
        [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
    ]
    return vertices, joints, np.asarray(layer.faces, dtype=np.int64)


def boundary_loop(faces: np.ndarray) -> np.ndarray:
    counts: Counter[tuple[int, int]] = Counter()
    for face in faces:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            counts[tuple(sorted((int(a), int(b))))] += 1
    adjacency: dict[int, list[int]] = defaultdict(list)
    for (a, b), count in counts.items():
        if count == 1:
            adjacency[a].append(b)
            adjacency[b].append(a)
    if not adjacency or any(len(neighbors) != 2 for neighbors in adjacency.values()):
        raise ValueError("MANO mesh must have one degree-2 wrist boundary")

    start = min(adjacency)
    loop, previous, current = [start], None, start
    while True:
        following = next(value for value in adjacency[current] if value != previous)
        if following == start:
            break
        if following in loop:
            raise ValueError("MANO wrist boundary contains multiple loops")
        loop.append(following)
        previous, current = current, following
    if len(loop) != len(adjacency):
        raise ValueError("MANO wrist boundary contains multiple loops")
    return np.asarray(loop, dtype=np.int64)


def _neighbors(faces: np.ndarray, count: int) -> list[set[int]]:
    result = [set() for _ in range(count)]
    for a, b, c in faces:
        result[a].update((int(b), int(c)))
        result[b].update((int(a), int(c)))
        result[c].update((int(a), int(b)))
    return result


def build_forearm(
    vertices: np.ndarray,
    joints: np.ndarray,
    faces: np.ndarray,
    *,
    direction: np.ndarray | None = None,
    length: float = 0.24,
    ring_count: int = 13,
    elbow_scale: float = 1.32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weld a smooth capped forearm to the open MANO wrist without moving MANO."""
    if not 0 < length <= 0.30 or ring_count < 4:
        raise ValueError("length must be in (0, 0.30] and ring_count must be >= 4")
    loop = boundary_loop(faces)
    axis = _unit(
        np.asarray(direction, dtype=np.float64)
        if direction is not None
        else joints[0] - joints[[1, 5, 9, 13, 17]].mean(axis=0)
    )
    boundary = vertices[loop]
    center = boundary.mean(axis=0)
    if np.cross(boundary[1] - boundary[0], axis) @ ((boundary[0] + boundary[1]) / 2 - center) < 0:
        loop = loop[::-1].copy()
        boundary = vertices[loop]

    neighbors, boundary_ids = _neighbors(faces, len(vertices)), set(loop.tolist())
    tangents = []
    for index in loop:
        interior = [value for value in neighbors[index] if value not in boundary_ids]
        local = vertices[index] - vertices[interior].mean(axis=0) if interior else axis
        if local @ axis < 0:
            local *= -1
        tangents.append(_unit(0.72 * _unit(local) + 0.28 * axis))
    tangents = np.asarray(tangents)
    if tangents.mean(axis=0) @ axis < 0:
        tangents *= -1

    radial = boundary - center
    radial -= np.outer(radial @ axis, axis)
    rings = []
    for ring_index in range(1, ring_count + 1):
        t = ring_index / ring_count
        blend_t = min(1.0, t / 0.32)
        blend = blend_t * blend_t * (3 - 2 * blend_t)
        scale_t = t * t * (3 - 2 * t)
        tangent_ring = boundary + tangents * length * t
        regular_ring = center + axis * length * t + radial * (1 + (elbow_scale - 1) * scale_t)
        rings.append(tangent_ring * (1 - blend) + regular_ring * blend)

    output_vertices = np.concatenate((vertices, *rings), axis=0)
    output_faces, previous, width = faces.tolist(), loop, len(loop)
    for ring_index in range(ring_count):
        current = np.arange(len(vertices) + ring_index * width, len(vertices) + (ring_index + 1) * width)
        for index in range(width):
            following = (index + 1) % width
            output_faces.extend(
                ([int(previous[index]), int(previous[following]), int(current[following])],
                 [int(previous[index]), int(current[following]), int(current[index])])
            )
        previous = current
    cap = len(output_vertices)
    output_vertices = np.concatenate((output_vertices, output_vertices[previous].mean(axis=0, keepdims=True)))
    output_faces.extend(
        [int(previous[index]), int(previous[(index + 1) % width]), cap] for index in range(width)
    )
    return output_vertices, np.asarray(output_faces, dtype=np.int64), loop


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    with path.open("w", encoding="ascii") as file:
        file.writelines(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in vertices)
        file.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces)
