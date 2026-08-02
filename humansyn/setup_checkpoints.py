"""Create repository-local soft links for all HumanSyn model assets."""

from __future__ import annotations

import os
from pathlib import Path

from humansyn.paths import CHECKPOINT_ROOT, PACKAGE_ROOT


DEFAULT_TARGETS = {
    "Wan2.2-I2V-A14B": Path("/share/maochuan/ckpt/Wan2.2-I2V-A14B"),
    "video_depth_anything_vitl.pth": Path(
        "/share/maochuan/code/do-as-i-do/depth_estimation/checkpoints/video_depth_anything_vitl.pth"
    ),
    "hawor_weights": Path(
        "/share/maochuan/code/do-as-i-do/reconstruction/modules/HaWoR/weights"
    ),
    "mano/MANO_LEFT.pkl": Path("/share/maochuan/code/EgoAnchor/weights/mano/MANO_LEFT.pkl"),
    "mano/MANO_RIGHT.pkl": Path("/share/maochuan/code/EgoAnchor/weights/mano/MANO_RIGHT.pkl"),
    "mano/default_right_mano_params.npz": Path(
        "/share/maochuan/code/EgoAnchor/visualizations/20260724T055419Z_05_right_mano_camera_params.npz"
    ),
    "mano/mano_mean_params.npz": Path(
        "/share/maochuan/code/do-as-i-do/reconstruction/modules/HaWoR/hawor_DATA/data/mano_mean_params.npz"
    ),
}


def link(link_path: Path, target: Path) -> None:
    target = target.expanduser().absolute()
    if not target.exists():
        raise FileNotFoundError(f"checkpoint target is missing: {target}")
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        if Path(os.readlink(link_path)) == target:
            return
        raise FileExistsError(f"different symlink exists: {link_path} -> {os.readlink(link_path)}")
    if link_path.exists():
        raise FileExistsError(f"refusing to replace existing path: {link_path}")
    link_path.symlink_to(target, target_is_directory=target.is_dir())


def setup() -> None:
    for relative, target in DEFAULT_TARGETS.items():
        link(CHECKPOINT_ROOT / relative, target)
    backend = PACKAGE_ROOT / "hawor_backend"
    link(backend / "_DATA/data/mano_mean_params.npz", CHECKPOINT_ROOT / "mano/mano_mean_params.npz")
    link(backend / "weights", CHECKPOINT_ROOT / "hawor_weights")
    link(backend / "_DATA/data/mano/MANO_RIGHT.pkl", CHECKPOINT_ROOT / "mano/MANO_RIGHT.pkl")
    link(backend / "_DATA/data_left/mano_left/MANO_LEFT.pkl", CHECKPOINT_ROOT / "mano/MANO_LEFT.pkl")


def main() -> int:
    setup()
    for relative in DEFAULT_TARGETS:
        path = CHECKPOINT_ROOT / relative
        print(f"{path} -> {path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
