#!/usr/bin/env python3
"""Estimate camera-space MANO parameters from a video with HaWoR.

This is the hand-only path needed before ``lift_wrist_from_depth.py``:
detection/tracking -> HaWoR -> temporal infilling -> MANO joints/vertices ->
numeric NPZ export.  Heavy model code and assets are reused from the repository
``hand_estimation`` directory.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parent
HAND_ALIGN_ROOT = ROOT.parent
BACKEND_ROOT = HAND_ALIGN_ROOT
DEFAULT_CHECKPOINT = BACKEND_ROOT / "weights/hawor/checkpoints/hawor.ckpt"
DEFAULT_INFILLER = BACKEND_ROOT / "weights/hawor/checkpoints/infiller.pt"

# HaWoR and MANO use repository-relative model paths. Import from the existing
# hand-only backend, then run inference with BACKEND_ROOT as the working dir.
sys.path.insert(0, str(BACKEND_ROOT))

import numpy as np
import torch

from hawor.utils.process import get_mano_faces, run_mano, run_mano_left
from scripts.scripts_test_video.detect_track_video import detect_track_video
from scripts.scripts_test_video.hawor_video import (
    hawor_infiller,
    hawor_motion_estimation,
)


WRIST_CLOSURE_FACES = np.array(
    [
        [92, 38, 234],
        [234, 38, 239],
        [38, 122, 239],
        [239, 122, 279],
        [122, 118, 279],
        [279, 118, 215],
        [118, 117, 215],
        [215, 117, 214],
        [117, 119, 214],
        [214, 119, 121],
        [119, 120, 121],
        [121, 120, 78],
        [120, 108, 78],
        [78, 108, 79],
    ],
    dtype=np.int32,
)

GENERATED_OUTPUT_NAMES = (
    "all_hand_meshes.npz",
    "camera_intrinsics.npy",
    "cam_space",
    "frames",
    "img_focal.txt",
    "world_space_res.pth",
)


def require_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def load_camera_intrinsics(path: Path) -> np.ndarray:
    """Load one OpenCV 3x3 pinhole intrinsic matrix."""
    resolved = require_file(path, "camera intrinsics")
    if resolved.suffix.lower() == ".npy":
        matrix = np.load(resolved, allow_pickle=False)
    elif resolved.suffix.lower() == ".npz":
        with np.load(resolved, allow_pickle=False) as archive:
            keys = [
                key
                for key in ("K", "camera_intrinsics", "intrinsics")
                if key in archive
            ]
            if not keys and len(archive.files) == 1:
                keys = archive.files
            if len(keys) != 1:
                raise ValueError(
                    f"cannot identify one intrinsic matrix in {resolved}: {archive.files}"
                )
            matrix = archive[keys[0]]
    else:
        matrix = np.loadtxt(resolved)
    matrix = np.asarray(matrix, dtype=np.float64).squeeze()
    if matrix.size == 9:
        matrix = matrix.reshape(3, 3)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"intrinsics must be a finite (3,3) matrix, got {matrix.shape}")
    if abs(matrix[2, 2]) < 1e-12:
        raise ValueError("intrinsics K[2,2] must be non-zero")
    matrix = matrix / matrix[2, 2]
    if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise ValueError("intrinsics fx and fy must be positive")
    if not np.allclose(matrix[2], [0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError("intrinsics last row must be [0,0,1]")
    return matrix.astype(np.float32)


def build_mano_meshes(
    trans: torch.Tensor,
    root_orient: torch.Tensor,
    theta: torch.Tensor,
    beta: torch.Tensor,
) -> dict[str, np.ndarray]:
    """Run left/right MANO and return camera-space geometry."""
    faces_right = np.concatenate(
        [get_mano_faces(), WRIST_CLOSURE_FACES], axis=0
    ).astype(np.int32)
    faces_left = faces_right[:, [0, 2, 1]]
    right = run_mano(
        trans[1:2],
        root_orient[1:2],
        theta[1:2],
        betas=beta[1:2],
        use_cuda=True,
    )
    left = run_mano_left(
        trans[0:1],
        root_orient[0:1],
        theta[0:1],
        betas=beta[0:1],
        use_cuda=True,
    )
    return {
        "left_vertices": left["vertices"][0].detach().cpu().numpy(),
        "left_faces": faces_left,
        "left_joints": left["joints"][0].detach().cpu().numpy(),
        "right_vertices": right["vertices"][0].detach().cpu().numpy(),
        "right_faces": faces_right,
        "right_joints": right["joints"][0].detach().cpu().numpy(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("video_path", type=Path, help="video file or directory of PNG frames")
    parser.add_argument(
        "--camera-intrinsics",
        type=Path,
        required=True,
        help=(
            "required complete OpenCV 3x3 camera matrix; HaWoR is not allowed "
            "to infer or fall back to a scalar/default focal length"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="sequence output directory; default: mano_est_lift/output/<video>",
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--infiller-weight", type=Path, default=DEFAULT_INFILLER)
    parser.add_argument(
        "--keep-frames",
        action="store_true",
        help="keep extracted RGB frames after successful parameter export",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="clear this generated sequence output before detection/tracking and MANO",
    )
    return parser


def estimate(args: argparse.Namespace) -> Path:
    """Run estimation and return the generated all_hand_meshes.npz path."""
    input_path = args.video_path.expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"input video/frames not found: {input_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("HaWoR hand estimation requires a CUDA-capable GPU")

    video_name = input_path.name if input_path.is_dir() else input_path.stem
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (HAND_ALIGN_ROOT / "output" / video_name)
    )
    if args.force and output_dir.is_dir():
        # Remove only artifacts owned by this estimator. In particular, do not
        # recursively clear an arbitrary user-supplied --output-dir.
        generated = list(GENERATED_OUTPUT_NAMES)
        generated.extend(path.name for path in output_dir.glob("tracks_*"))
        for name in sorted(set(generated)):
            path = output_dir / name
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
    output_dir.mkdir(parents=True, exist_ok=True)

    if getattr(args, "camera_intrinsics", None) is None:
        raise ValueError(
            "camera_intrinsics is required; HaWoR may not infer or use a "
            "default camera matrix"
        )
    intrinsics_path = args.camera_intrinsics.expanduser().resolve()
    provided_intrinsics = load_camera_intrinsics(intrinsics_path)

    args.video_path = str(input_path)
    args.camera_intrinsics = provided_intrinsics.copy()
    # The backend only consults img_focal when camera_intrinsics is absent.
    # Keep it unset so no programmatic caller can provide a competing scalar.
    args.img_focal = None
    args.checkpoint = str(require_file(args.checkpoint, "HaWoR checkpoint"))
    args.infiller_weight = str(require_file(args.infiller_weight, "infiller checkpoint"))
    args.input_type = "file"
    args.static_camera = True
    os.environ["HAWOR_SEQUENCE_DIR"] = str(output_dir)

    previous_cwd = Path.cwd()
    try:
        os.chdir(BACKEND_ROOT)
        start_idx, end_idx, seq_folder, _ = detect_track_video(args)
        frame_chunks, camera_intrinsics = hawor_motion_estimation(
            args, start_idx, end_idx, seq_folder
        )
        camera_intrinsics = np.asarray(camera_intrinsics, dtype=np.float32)
        if camera_intrinsics.shape != (3, 3) or not np.allclose(
            camera_intrinsics,
            provided_intrinsics,
            rtol=1e-6,
            atol=1e-6,
        ):
            raise RuntimeError(
                "HaWoR did not use the supplied camera intrinsics: "
                f"provided={provided_intrinsics.tolist()}, "
                f"used={camera_intrinsics.tolist()}"
            )
        trans, root_orient, theta, beta, valid = hawor_infiller(
            args,
            start_idx,
            end_idx,
            frame_chunks,
            static_camera=True,
        )
        geometry = build_mano_meshes(trans, root_orient, theta, beta)
    finally:
        os.chdir(previous_cwd)

    # HaWoR uses axis-angle: root_orient [T,3], theta [T,45], beta [T,10].
    # "pose" is the standard concatenation of global/root and local pose.
    payload: dict[str, np.ndarray] = dict(geometry)
    for index, hand in enumerate(("left", "right")):
        trans_np = trans[index].detach().cpu().numpy()
        root_np = root_orient[index].detach().cpu().numpy()
        theta_np = theta[index].detach().cpu().numpy()
        beta_np = beta[index].detach().cpu().numpy()
        frame_valid = np.asarray(valid[index], dtype=bool)
        globally_valid = bool(frame_valid.all())
        payload.update(
            {
                f"{hand}_trans": trans_np,
                f"{hand}_rot": root_np,
                f"{hand}_hand_pose": theta_np,
                f"{hand}_betas": beta_np,
                f"{hand}_valid": np.asarray(globally_valid),
                f"{hand}_frame_valid": frame_valid,
                # Explicit semantic aliases requested by the lift pipeline.
                f"{hand}_pose": np.concatenate([root_np, theta_np], axis=-1),
                f"{hand}_theta": theta_np.copy(),
                f"{hand}_beta": beta_np.copy(),
            }
        )
    payload["camera_intrinsics"] = np.asarray(camera_intrinsics, dtype=np.float32)
    payload["camera_intrinsics_source"] = np.asarray(str(intrinsics_path))
    payload["camera_intrinsics_verified"] = np.asarray(True)
    payload["mano_parameter_convention"] = np.asarray(
        "axis-angle: pose=[root_orient(3), theta(45)], beta=10"
    )

    output = output_dir / "all_hand_meshes.npz"
    np.savez_compressed(output, **payload)
    np.save(output_dir / "camera_intrinsics.npy", camera_intrinsics)
    effective_focal = float(
        np.sqrt(camera_intrinsics[0, 0] * camera_intrinsics[1, 1])
    )
    (output_dir / "img_focal.txt").write_text(
        f"{effective_focal}\n", encoding="utf-8"
    )

    # Keep cached tracks/camera-space estimates, but extracted RGB is optional.
    extracted = output_dir / "extracted_images"
    if extracted.is_dir() and not args.keep_frames:
        shutil.rmtree(extracted)

    print(f"frames:             {trans.shape[1]}")
    print(f"camera intrinsics source: {intrinsics_path}")
    print(f"camera intrinsics (verified as supplied):\n{camera_intrinsics}")
    print(f"MANO result:        {output}")
    print("saved per hand:     trans, rot, hand_pose, betas, pose, theta, beta")
    print(f"lift input:         {output}")
    return output


def main() -> int:
    estimate(build_parser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
