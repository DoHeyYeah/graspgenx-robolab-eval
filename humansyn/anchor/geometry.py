"""Calibrated RGB-D tabletop hand anchoring adapted from EgoS2/HumanSyn."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from humansyn.anchor.mano_geometry import build_forearm, reconstruct_mano
from humansyn.paths import CHECKPOINT_ROOT


def validate_intrinsics(value: np.ndarray) -> np.ndarray:
    k = np.asarray(value, np.float64).squeeze()
    if k.shape != (3, 3) or not np.isfinite(k).all():
        raise ValueError(f"intrinsics must be finite 3x3, got {k.shape}")
    if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError("intrinsics must be an OpenCV pinhole matrix")
    return k


def validate_camera_to_world(value: np.ndarray) -> np.ndarray:
    transform = np.asarray(value, np.float64).squeeze()
    if transform.shape == (3, 4):
        transform = np.vstack((transform, [0.0, 0.0, 0.0, 1.0]))
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f"extrinsics must be finite 4x4 (or 3x4), got {transform.shape}")
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError("extrinsics last row must be [0,0,0,1]")
    if not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=2e-3):
        raise ValueError("extrinsics rotation is not orthonormal")
    return transform


def camera_table_plane(camera_to_world: np.ndarray, table_height: float) -> tuple[np.ndarray, float]:
    """Return n,d for camera-space table plane n@X+d=0."""
    c2w = validate_camera_to_world(camera_to_world)
    if not np.isfinite(table_height):
        raise ValueError("table_height must be finite")
    normal = c2w[2, :3].copy()
    normal /= np.linalg.norm(normal)
    return normal, float(c2w[2, 3] - table_height)


def intersect_table(pixel: np.ndarray, intrinsics: np.ndarray,
                    plane: tuple[np.ndarray, float]) -> np.ndarray:
    k = validate_intrinsics(intrinsics)
    uv = np.asarray(pixel, np.float64)
    if uv.shape != (2,) or not np.isfinite(uv).all():
        raise ValueError("pixel must be a finite 2-vector")
    normal, offset = plane
    ray = np.linalg.inv(k) @ np.array([uv[0], uv[1], 1.0])
    denominator = float(normal @ ray)
    if abs(denominator) < 1e-10:
        raise ValueError("camera ray is parallel to the table")
    scale = -float(offset) / denominator
    if scale <= 0:
        raise ValueError(f"pixel {uv.tolist()} intersects the table behind the camera")
    return ray * scale


def world_to_camera(point: np.ndarray, camera_to_world: np.ndarray) -> np.ndarray:
    c2w = validate_camera_to_world(camera_to_world)
    point = np.asarray(point, np.float64)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("world point must be a finite 3-vector")
    return c2w[:3, :3].T @ (point - c2w[:3, 3])


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-10:
        raise ValueError("cannot normalize a zero vector")
    return vector / norm


def create_mano_mesh(image_shape: tuple[int, int], intrinsics: np.ndarray,
                     camera_to_world: np.ndarray, table_height: float, *,
                     side: str = "right",
                     wrist_pixel: tuple[float, float] | None = None,
                     finger_pixel: tuple[float, float] | None = None,
                     clearance_m: float = 0.002,
                     theta: np.ndarray | None = None,
                     beta_source: Path | None = None,
                     forearm_length_m: float = 0.18,
                     ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Place a palm-down MANO+forearm mesh on the supplied world table."""
    from scipy.spatial.transform import Rotation

    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    height, width = image_shape
    wrist = np.asarray(wrist_pixel or (0.78 * width, 0.98 * height), np.float64)
    finger = np.asarray(finger_pixel or (0.72 * width, 0.62 * height), np.float64)
    plane = camera_table_plane(camera_to_world, table_height)
    wrist_target = intersect_table(wrist, intrinsics, plane)
    finger_target = intersect_table(finger, intrinsics, plane)
    beta_path = beta_source or CHECKPOINT_ROOT / "mano" / "default_right_mano_params.npz"
    if not beta_path.exists():
        raise FileNotFoundError(f"default MANO parameters not found: {beta_path}")
    with np.load(beta_path, allow_pickle=False) as archive:
        beta = np.asarray(archive["beta"], np.float32)
    theta_value = np.zeros(45, np.float32) if theta is None else np.asarray(theta, np.float32)
    if beta.shape != (10,) or theta_value.shape != (45,):
        raise ValueError("MANO beta/theta must have shapes (10,) and (45,)")
    canonical = {"pose": np.zeros(3, np.float32), "theta": np.zeros(45, np.float32),
                 "beta": beta, "translation": np.zeros(3, np.float32)}
    _, joints0, _ = reconstruct_mano(canonical, side)
    finger_local = _unit(joints0[[8, 12, 16, 20]].mean(0) - joints0[0])
    lateral_local = joints0[5] - joints0[17]
    lateral_local = _unit(lateral_local - finger_local * (lateral_local @ finger_local))
    local_basis = np.column_stack((lateral_local, finger_local,
                                   _unit(np.cross(lateral_local, finger_local))))
    table_normal, table_offset = plane
    finger_camera = _unit(finger_target - wrist_target)
    lateral_camera = _unit(np.cross(finger_camera, table_normal))
    probe = wrist_target + lateral_camera * 0.02
    probe_uv = intrinsics @ probe
    if probe_uv[0] / probe_uv[2] > wrist[0]:
        lateral_camera *= -1
    desired_basis = np.column_stack((lateral_camera, finger_camera,
                                     _unit(np.cross(lateral_camera, finger_camera))))
    pose = Rotation.from_matrix(desired_basis @ local_basis.T).as_rotvec().astype(np.float32)
    vertices, joints, faces = reconstruct_mano(
        {**canonical, "pose": pose, "theta": theta_value}, side)
    translation = wrist_target - joints[0]
    vertices += translation
    joints += translation
    correction = (clearance_m - float((vertices @ table_normal + table_offset).min())) * table_normal
    vertices += correction
    joints += correction
    translation += correction
    vertices, faces, _ = build_forearm(vertices, joints, faces, length=forearm_length_m)
    return vertices, faces, {
        "side": np.asarray(side), "pose": pose, "theta": theta_value, "beta": beta,
        "translation": translation.astype(np.float32),
        "wrist_pixel_target": wrist.astype(np.float32),
        "finger_pixel_target": finger.astype(np.float32),
    }


def rasterize_mesh(vertices: np.ndarray, faces: np.ndarray, intrinsics: np.ndarray,
                   image_shape: tuple[int, int], light_camera: np.ndarray,
                   skin_rgb: tuple[int, int, int] = (196, 142, 116),
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CPU triangle z-buffer producing metric camera-z and Lambert RGB."""
    points, triangles = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    k = validate_intrinsics(intrinsics)
    height, width = image_shape
    zbuf = np.full((height, width), np.inf, np.float64)
    rgb = np.zeros((height, width, 3), np.uint8)
    projected = points @ k.T
    uv = projected[:, :2] / np.maximum(projected[:, 2:3], 1e-12)
    base, light = np.asarray(skin_rgb, np.float64), np.asarray(light_camera, np.float64)
    for face in triangles:
        xyz, pix = points[face], uv[face]
        if np.any(xyz[:, 2] <= 1e-6):
            continue
        x0, x1 = max(0, int(np.floor(pix[:, 0].min()))), min(width - 1, int(np.ceil(pix[:, 0].max())))
        y0, y1 = max(0, int(np.floor(pix[:, 1].min()))), min(height - 1, int(np.ceil(pix[:, 1].max())))
        if x1 < x0 or y1 < y0:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        px, py = xx + 0.5, yy + 0.5
        den = ((pix[1, 1] - pix[2, 1]) * (pix[0, 0] - pix[2, 0]) +
               (pix[2, 0] - pix[1, 0]) * (pix[0, 1] - pix[2, 1]))
        if abs(den) < 1e-12:
            continue
        w0 = ((pix[1, 1] - pix[2, 1]) * (px - pix[2, 0]) +
              (pix[2, 0] - pix[1, 0]) * (py - pix[2, 1])) / den
        w1 = ((pix[2, 1] - pix[0, 1]) * (px - pix[2, 0]) +
              (pix[0, 0] - pix[2, 0]) * (py - pix[2, 1])) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        inv_z = w0 / xyz[0, 2] + w1 / xyz[1, 2] + w2 / xyz[2, 2]
        face_depth = np.divide(1.0, inv_z, out=np.full_like(inv_z, np.inf), where=inv_z > 0)
        region = zbuf[y0:y1 + 1, x0:x1 + 1]
        update = inside & (face_depth < region)
        if update.any():
            normal = _unit(np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0]))
            intensity = 0.42 + 0.58 * abs(float(normal @ _unit(light - xyz.mean(0))))
            region[update] = face_depth[update]
            rgb_region = rgb[y0:y1 + 1, x0:x1 + 1]
            rgb_region[update] = np.clip(np.round(base * intensity), 0, 255)
    mask = np.isfinite(zbuf)
    return np.where(mask, zbuf, 0).astype(np.float32), rgb, mask


def project_shadow(vertices: np.ndarray, plane: tuple[np.ndarray, float],
                   light_camera: np.ndarray) -> np.ndarray:
    normal, offset = plane
    light = np.asarray(light_camera, np.float64)
    rays = np.asarray(vertices, np.float64) - light
    denominator = rays @ normal
    if np.any(np.abs(denominator) < 1e-10):
        raise ValueError("a light ray is parallel to the table")
    scale = -(float(normal @ light) + offset) / denominator
    if np.any(scale <= 0):
        raise ValueError("light does not cast the complete mesh onto the table")
    return light + scale[:, None] * rays


def rasterize_silhouette(vertices: np.ndarray, faces: np.ndarray, intrinsics: np.ndarray,
                         image_shape: tuple[int, int], supersample: int = 3) -> np.ndarray:
    height, width = image_shape
    projected = vertices @ validate_intrinsics(intrinsics).T
    uv = projected[:, :2] / np.maximum(projected[:, 2:3], 1e-9)
    canvas = Image.new("L", (width * supersample, height * supersample))
    draw = ImageDraw.Draw(canvas)
    for face in np.asarray(faces, np.int64):
        if np.all(vertices[face, 2] > 0):
            draw.polygon([tuple(uv[index] * supersample) for index in face], fill=255)
    return np.asarray(canvas.resize((width, height), Image.Resampling.LANCZOS)
                      .filter(ImageFilter.GaussianBlur(2.0)), np.float32) / 255.0


def anchor_hand(image: np.ndarray, scene_depth: np.ndarray, intrinsics: np.ndarray,
                camera_to_world: np.ndarray, table_height: float,
                light_position_world: np.ndarray, output_dir: Path, *,
                side: str = "right", wrist_pixel: tuple[float, float] | None = None,
                finger_pixel: tuple[float, float] | None = None,
                vertices: np.ndarray | None = None, faces: np.ndarray | None = None,
                ) -> dict[str, Path]:
    """Render/anchor one hand, update metric depth, and save all stage assets."""
    rgb, depth = np.asarray(image, np.uint8), np.asarray(scene_depth, np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
        raise ValueError("image must be HxWx3 and scene_depth a matching HxW")
    k, c2w = validate_intrinsics(intrinsics), validate_camera_to_world(camera_to_world)
    light_camera = world_to_camera(light_position_world, c2w)
    plane, params = camera_table_plane(c2w, table_height), {}
    if vertices is None or faces is None:
        vertices, faces, params = create_mano_mesh(
            depth.shape, k, c2w, table_height, side=side,
            wrist_pixel=wrist_pixel, finger_pixel=finger_pixel)
    vertices, faces = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    hand_depth, hand_rgb, hand_mask = rasterize_mesh(vertices, faces, k, depth.shape, light_camera)
    scene_valid = np.isfinite(depth) & (depth > 0)
    visible = hand_mask & (~scene_valid | (hand_depth < depth + 1e-4))
    if not visible.any():
        raise RuntimeError("anchored hand is fully occluded or outside the image")
    shadow = rasterize_silhouette(project_shadow(vertices, plane, light_camera), faces, k, depth.shape)
    shadow[visible] = 0
    alpha = 0.28 * shadow[..., None]
    anchored = np.clip(np.round(rgb * (1 - alpha) + np.array([18, 14, 12]) * alpha), 0, 255).astype(np.uint8)
    anchored[visible] = hand_rgb[visible]
    updated_depth = np.where(scene_valid, depth, 0).astype(np.float32)
    updated_depth[visible] = hand_depth[visible]
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = {"image": out / "anchored.png", "depth": out / "anchored_depth.npy",
             "hand_depth": out / "hand_depth.npy", "hand_mask": out / "hand_mask.png",
             "params": out / "anchor_mano.npz", "manifest": out / "anchor_manifest.json"}
    Image.fromarray(anchored).save(paths["image"])
    Image.fromarray(visible.astype(np.uint8) * 255).save(paths["hand_mask"])
    Image.fromarray(np.clip(np.round(shadow * 255), 0, 255).astype(np.uint8)).save(out / "shadow_mask.png")
    np.save(paths["depth"], updated_depth, allow_pickle=False)
    np.save(paths["hand_depth"], np.where(visible, hand_depth, 0).astype(np.float32), allow_pickle=False)
    np.savez_compressed(paths["params"], **params, mesh_vertices=vertices.astype(np.float32),
                        mesh_faces=faces.astype(np.int32), camera_intrinsics=k.astype(np.float32),
                        camera_to_world=c2w.astype(np.float32), table_height_world=np.float32(table_height),
                        light_position_world=np.asarray(light_position_world, np.float32),
                        light_position_camera=light_camera.astype(np.float32))
    manifest: dict[str, Any] = {
        "schema_version": 1, "coordinate_system": "OpenCV camera; metres", "side": side,
        "visible_hand_pixels": int(visible.sum()),
        "table": {"world_z_m": float(table_height), "normal_camera": plane[0].tolist(),
                  "offset_camera_m": float(plane[1])},
        "light": {"world_m": np.asarray(light_position_world).tolist(), "camera_m": light_camera.tolist()},
        "outputs": {key: path.name for key, path in paths.items() if key != "manifest"},
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return paths
