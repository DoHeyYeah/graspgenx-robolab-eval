"""Validation for the HumanSyn/HaWoR NPZ action contract."""

from pathlib import Path

import numpy as np


def validate_action_npz(path: Path, frame_count: int | None = None) -> int:
    with np.load(path, allow_pickle=False) as archive:
        required = []
        for side in ("left", "right"):
            required.extend(
                f"{side}_{name}" for name in
                ("trans", "rot", "hand_pose", "betas", "pose", "theta", "beta", "valid", "frame_valid")
            )
        missing = [key for key in required if key not in archive]
        if missing:
            raise KeyError(f"action NPZ misses keys: {missing}")
        count = len(archive["right_trans"])
        if frame_count is not None and count != frame_count:
            raise ValueError(f"action has {count} frames, expected {frame_count}")
        for side in ("left", "right"):
            if len(archive[f"{side}_trans"]) != count:
                raise ValueError(f"{side}_trans frame count differs")
            frame_valid = archive[f"{side}_frame_valid"]
            if frame_valid.shape != (count,):
                raise ValueError(f"{side}_frame_valid must have shape ({count},)")
            if archive[f"{side}_valid"].shape != ():
                raise ValueError(f"{side}_valid must be one scalar")
        intrinsic_key = "lift_camera_intrinsics" if "lift_camera_intrinsics" in archive else "camera_intrinsics"
        if intrinsic_key not in archive or archive[intrinsic_key].shape != (3, 3):
            raise ValueError("action NPZ must contain a 3x3 camera intrinsic matrix")
    return count

