"""Absolute-IK waypoint and action-program utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


def _as_vector(value: Sequence[float], size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return array


def normalize_quaternion_wxyz(quaternion: Sequence[float]) -> np.ndarray:
    quat = _as_vector(quaternion, 4, "quaternion_wxyz")
    norm = float(np.linalg.norm(quat))
    if norm < 1e-8:
        raise ValueError("Quaternion norm is zero")
    return quat / norm


def quaternion_multiply_wxyz(left: Sequence[float], right: Sequence[float]) -> np.ndarray:
    w1, x1, y1, z1 = normalize_quaternion_wxyz(left)
    w2, x2, y2, z2 = normalize_quaternion_wxyz(right)
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )


def quaternion_inverse_wxyz(quaternion: Sequence[float]) -> np.ndarray:
    w, x, y, z = normalize_quaternion_wxyz(quaternion)
    return np.asarray([w, -x, -y, -z], dtype=np.float32)


@dataclass(frozen=True)
class AbsoluteIKWaypoint:
    """EEF-frame world target held for a fixed number of environment steps."""

    position: Sequence[float]
    quaternion_wxyz: Sequence[float]
    gripper_closed: bool
    steps: int
    phase: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _as_vector(self.position, 3, "position"))
        object.__setattr__(
            self,
            "quaternion_wxyz",
            normalize_quaternion_wxyz(self.quaternion_wxyz),
        )
        if self.steps <= 0:
            raise ValueError(f"Waypoint steps must be positive, got {self.steps}")
        if not self.phase:
            raise ValueError("Waypoint phase must be non-empty")

    def to_action(self, eef_offset_wxyz: Sequence[float]) -> np.ndarray:
        """Convert EEF target to RoboLab's controlled base_link target.

        DroidIKActionCfg controls ``base_link`` while plans use ``eef_frame``:
        ``q_base = q_eef * inverse(EEF_OFFSET_ROT)``.
        """

        base_quat = quaternion_multiply_wxyz(
            self.quaternion_wxyz,
            quaternion_inverse_wxyz(eef_offset_wxyz),
        )
        return np.concatenate(
            [
                np.asarray(self.position, dtype=np.float32),
                base_quat,
                np.asarray([1.0 if self.gripper_closed else 0.0], dtype=np.float32),
            ]
        )


@dataclass(frozen=True)
class ActionFrame:
    """One action repeated for ``steps`` and labeled for provenance."""

    action: Sequence[float]
    steps: int
    phase: str
    primitive_index: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "action", _as_vector(self.action, 8, "action"))
        if self.steps <= 0:
            raise ValueError(f"ActionFrame steps must be positive, got {self.steps}")
        if not self.phase:
            raise ValueError("ActionFrame phase must be non-empty")


def waypoints_to_frames(
    waypoints: Iterable[AbsoluteIKWaypoint],
    *,
    eef_offset_wxyz: Sequence[float],
    primitive_index: int,
) -> list[ActionFrame]:
    return [
        ActionFrame(
            action=waypoint.to_action(eef_offset_wxyz),
            steps=waypoint.steps,
            phase=waypoint.phase,
            primitive_index=primitive_index,
        )
        for waypoint in waypoints
    ]
