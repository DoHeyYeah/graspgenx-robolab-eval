"""End-to-end anchor -> video -> VDA -> HaWoR -> depth-lift pipeline."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from humansyn.action_contract import validate_action_npz
from humansyn.anchor.geometry import anchor_hand, validate_camera_to_world, validate_intrinsics
from humansyn.depth.calibrate_sequence import calibrate_sequence
from humansyn.hawor_backend.depth_mano.sequence import DepthSequence
from humansyn.paths import CHECKPOINT_ROOT, REPO_ROOT


STAGES = ("anchor", "video", "vda", "calibrate", "hawor", "lift")


def run_command(command: list[str], *, cwd: Path = REPO_ROOT) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def resize_inputs(image_path: Path, depth_path: Path, intrinsics_path: Path,
                  output_dir: Path, width: int, height: int) -> tuple[Path, Path, Path]:
    image = Image.open(image_path).convert("RGB")
    old_width, old_height = image.size
    depth = np.asarray(np.load(depth_path, allow_pickle=False), np.float32)
    if depth.shape != (old_height, old_width):
        raise ValueError(f"depth {depth.shape} does not match image {(old_height, old_width)}")
    k = validate_intrinsics(np.load(intrinsics_path, allow_pickle=False)).copy()
    if (old_width, old_height) != (width, height):
        image = image.resize((width, height), Image.Resampling.LANCZOS)
        depth = np.asarray(Image.fromarray(depth, mode="F").resize((width, height), Image.Resampling.NEAREST))
        sx, sy = width / old_width, height / old_height
        k[0, 0] *= sx
        k[0, 2] *= sx
        k[1, 1] *= sy
        k[1, 2] *= sy
    output_dir.mkdir(parents=True, exist_ok=True)
    image_out, depth_out, k_out = output_dir / "frame0.png", output_dir / "depth0.npy", output_dir / "intrinsics.npy"
    image.save(image_out)
    np.save(depth_out, depth.astype(np.float32), allow_pickle=False)
    np.save(k_out, k.astype(np.float32), allow_pickle=False)
    return image_out, depth_out, k_out


def export_depth(sequence_manifest: Path, output: Path) -> int:
    sequence = DepthSequence(sequence_manifest)
    values = np.stack([sequence[index] for index in range(len(sequence))]).astype(np.float32)
    np.save(output, values, allow_pickle=False)
    return len(sequence)


def run_pipeline(args: argparse.Namespace) -> Path:
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    work = output / "work"
    work.mkdir(exist_ok=True)
    extrinsics = validate_camera_to_world(np.load(args.extrinsics, allow_pickle=False))
    if args.extrinsics_convention == "world-to-camera":
        extrinsics = np.linalg.inv(extrinsics)
    image_path, depth_path, k_path = resize_inputs(
        args.image, args.depth, args.intrinsics, work / "input", args.width, args.height
    )
    np.save(work / "input/camera_to_world.npy", extrinsics.astype(np.float32), allow_pickle=False)
    k = np.load(k_path, allow_pickle=False)
    stop_index = STAGES.index(args.stop_after)

    anchor_dir = work / "anchor"
    anchor_manifest = anchor_dir / "anchor_manifest.json"
    if not (args.resume and anchor_manifest.is_file()):
        anchor_hand(
            np.asarray(Image.open(image_path).convert("RGB")), np.load(depth_path, allow_pickle=False),
            k, extrinsics, args.table_height, np.asarray(args.light_position), anchor_dir,
            side=args.hand,
            wrist_pixel=tuple(args.wrist_pixel) if args.wrist_pixel else None,
            finger_pixel=tuple(args.finger_pixel) if args.finger_pixel else None,
        )
    if stop_index == 0:
        return anchor_manifest

    video = output / "generated.mp4"
    if not (args.resume and video.is_file()):
        command = [
            args.video_python, "-m", "humansyn.video_gen.generate_i2v",
            "--image", str(anchor_dir / "anchored.png"), "--instruction", args.instruction,
            "--output", str(video), "--hand", args.hand, "--width", str(args.width),
            "--height", str(args.height), "--num-frames", str(args.num_frames),
            "--fps", str(args.fps), "--config", str(args.video_config),
            "--checkpoint", str(args.video_checkpoint),
        ]
        if args.seed is not None:
            command.extend(("--seed", str(args.seed)))
        if args.video_steps is not None:
            command.extend(("--steps", str(args.video_steps)))
        if args.vram_limit_gb is not None:
            command.extend(("--vram-limit-gb", str(args.vram_limit_gb)))
        run_command(command)
    if stop_index == 1:
        return video

    relative_dir = work / "relative_depth"
    relative_manifest = relative_dir / "manifest.json"
    if not (args.resume and relative_manifest.is_file()):
        command = [args.vda_python, "-m", "humansyn.depth.estimate", str(video),
                   str(relative_dir), "--checkpoint", str(args.vda_checkpoint),
                   "--device", args.vda_device, "--process-res", str(args.vda_process_res)]
        if relative_dir.exists():
            command.append("--overwrite")
        run_command(command)
    if stop_index == 2:
        return relative_manifest

    metric_dir = work / "metric_depth"
    metric_manifest = metric_dir / "manifest.json"
    if not (args.resume and metric_manifest.is_file()):
        calibrate_sequence(
            relative_manifest=relative_manifest,
            metric_reference=anchor_dir / "anchored_depth.npy",
            output_dir=metric_dir, mode="full-image", masks=[], reference_frame=0,
            min_valid_pixels=args.min_calibration_pixels, overwrite=metric_dir.exists(),
        )
    if stop_index == 3:
        return metric_manifest

    hawor_dir = work / "hawor"
    raw_action = hawor_dir / "all_hand_meshes.npz"
    if not (args.resume and raw_action.is_file()):
        run_command([
            args.hawor_python,
            str(REPO_ROOT / "humansyn/hawor_backend/batch_pipeline/estimate_hands.py"),
            str(video), "--camera-intrinsics", str(k_path), "--output-dir", str(hawor_dir),
            "--checkpoint", str(args.hawor_checkpoint),
            "--infiller-weight", str(args.hawor_infiller), "--force",
        ])
    if stop_index == 4:
        return raw_action

    action = output / "human_action.npz"
    if not (args.resume and action.is_file()):
        run_command([
            args.hawor_python,
            str(REPO_ROOT / "humansyn/hawor_backend/batch_pipeline/lift_depth.py"),
            str(raw_action), str(metric_manifest), str(k_path), str(action),
            "--hand", args.hand,
        ])
    frame_count = export_depth(metric_manifest, output / "depth.npy")
    validate_action_npz(action, frame_count)
    shutil.copy2(k_path, output / "camera_intrinsics.npy")
    manifest = {
        "schema_version": 1,
        "pipeline": "anchor-wan2.2-vda-inverse-depth-calibration-improved-hawor-lift",
        "inputs": {"image": str(args.image.resolve()), "depth": str(args.depth.resolve()),
                   "intrinsics": str(args.intrinsics.resolve()), "extrinsics": str(args.extrinsics.resolve()),
                   "extrinsics_convention": args.extrinsics_convention,
                   "table_height_world_m": args.table_height,
                   "light_position_world_m": args.light_position},
        "frames": frame_count,
        "outputs": {"video": "generated.mp4", "depth": "depth.npy",
                    "intrinsics": "camera_intrinsics.npy", "action": "human_action.npz"},
        "work": {"anchor": str(anchor_manifest), "relative_depth": str(relative_manifest),
                 "metric_depth": str(metric_manifest), "raw_hawor": str(raw_action)},
    }
    manifest_path = output / "pipeline_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--extrinsics", type=Path, required=True)
    parser.add_argument("--extrinsics-convention", choices=("camera-to-world", "world-to-camera"), default="camera-to-world")
    parser.add_argument("--table-height", type=float, required=True)
    parser.add_argument("--light-position", type=float, nargs=3, required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hand", choices=("left", "right"), default="right")
    parser.add_argument("--wrist-pixel", type=float, nargs=2)
    parser.add_argument("--finger-pixel", type=float, nargs=2)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video-steps", type=int)
    parser.add_argument("--vram-limit-gb", type=float)
    parser.add_argument("--vda-process-res", type=int, default=518)
    parser.add_argument("--vda-device", default="cuda")
    parser.add_argument("--min-calibration-pixels", type=int, default=100)
    parser.add_argument("--video-python", default=sys.executable)
    parser.add_argument("--vda-python", default=sys.executable)
    parser.add_argument("--hawor-python", default=sys.executable)
    parser.add_argument("--video-config", type=Path, default=REPO_ROOT / "humansyn/video_gen/i2v_config.yaml")
    parser.add_argument("--video-checkpoint", type=Path, default=CHECKPOINT_ROOT / "Wan2.2-I2V-A14B")
    parser.add_argument("--vda-checkpoint", type=Path, default=CHECKPOINT_ROOT / "video_depth_anything_vitl.pth")
    parser.add_argument("--hawor-checkpoint", type=Path, default=CHECKPOINT_ROOT / "hawor_weights/hawor/checkpoints/hawor.ckpt")
    parser.add_argument("--hawor-infiller", type=Path, default=CHECKPOINT_ROOT / "hawor_weights/hawor/checkpoints/infiller.pt")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", choices=STAGES, default="lift")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.width <= 0 or args.height <= 0 or args.num_frames < 1 or (args.num_frames - 1) % 4:
        raise SystemExit("positive width/height and num_frames=4n+1 are required")
    print(run_pipeline(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
