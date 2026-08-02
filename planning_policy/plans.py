"""Plan schemas and JSON repository used by the three control policies."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from .actions import AbsoluteIKWaypoint
from .base import PolicyExhaustedError
from .types import PolicyContext


@dataclass(frozen=True)
class PnPPrimitive:
    name: str
    waypoints: tuple[AbsoluteIKWaypoint, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Primitive name must be non-empty")
        if not self.waypoints:
            raise ValueError(f"Primitive {self.name!r} has no waypoints")


@dataclass(frozen=True)
class PnPAttemptPlan:
    primitives: tuple[PnPPrimitive, ...]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class HumanAttemptPlan:
    actions: np.ndarray
    phase_labels: tuple[str, ...]
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        actions = np.asarray(self.actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 8:
            raise ValueError(f"Human actions must have shape (T, 8), got {actions.shape}")
        if len(actions) == 0:
            raise ValueError("Human action trajectory is empty")
        if not np.isfinite(actions).all():
            raise ValueError("Human action trajectory contains NaN or infinity")
        if self.phase_labels and len(self.phase_labels) != len(actions):
            raise ValueError("phase_labels length must match the action trajectory")
        object.__setattr__(self, "actions", actions)


class PlanProvider(Protocol):
    """Scene-aware providers may use env/env_cfg to generate each attempt."""

    def pnp_plan(
        self,
        context: PolicyContext,
        *,
        env: Any | None,
        env_cfg: Any | None,
    ) -> PnPAttemptPlan: ...

    def human_plan(
        self,
        context: PolicyContext,
        *,
        env: Any | None,
        env_cfg: Any | None,
    ) -> HumanAttemptPlan: ...


class JsonPlanRepository:
    """Load deterministic attempt candidates from a portable JSON file.

    A future GraspGenX or video-retargeting planner can implement ``PlanProvider``
    directly; the policies and collector do not need to change.
    """

    def __init__(self, path: Path, *, cycle_attempts: bool = False):
        self.path = path.resolve()
        self.base_dir = self.path.parent
        self.cycle_attempts = cycle_attempts
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data.get("schema_version") != 1:
            raise ValueError(f"Unsupported plan schema in {self.path}")
        tasks = data.get("tasks")
        if not isinstance(tasks, dict) or not tasks:
            raise ValueError("Plan file must contain a non-empty 'tasks' mapping")
        self._tasks = tasks

    def _attempt(self, context: PolicyContext) -> dict[str, Any]:
        task = self._tasks.get(context.task_name)
        if not isinstance(task, dict):
            raise PolicyExhaustedError(
                f"No plan entry for {context.task_name!r} in {self.path}"
            )
        declared = task.get("category")
        if declared != context.category:
            raise ValueError(
                f"Plan category mismatch for {context.task_name}: "
                f"classification={context.category}, plan={declared}"
            )
        attempts = task.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            raise PolicyExhaustedError(f"No attempts configured for {context.task_name}")
        index = context.attempt_index
        if self.cycle_attempts:
            index %= len(attempts)
        if index >= len(attempts):
            raise PolicyExhaustedError(
                f"Attempt {index} unavailable for {context.task_name}; "
                f"plan file contains {len(attempts)} candidate(s)"
            )
        attempt = attempts[index]
        if not isinstance(attempt, dict):
            raise ValueError(f"Attempt {index} must be a JSON object")
        return attempt

    @staticmethod
    def _waypoint(data: dict[str, Any], default_phase: str) -> AbsoluteIKWaypoint:
        gripper = data.get("gripper")
        if gripper not in {"open", "closed"}:
            raise ValueError("Waypoint gripper must be 'open' or 'closed'")
        return AbsoluteIKWaypoint(
            position=data["position"],
            quaternion_wxyz=data["quaternion_wxyz"],
            gripper_closed=gripper == "closed",
            steps=int(data.get("steps", 1)),
            phase=str(data.get("phase", default_phase)),
        )

    def pnp_plan(
        self,
        context: PolicyContext,
        *,
        env: Any | None = None,
        env_cfg: Any | None = None,
    ) -> PnPAttemptPlan:
        del env, env_cfg
        attempt = self._attempt(context)
        if "primitives" in attempt:
            raw_primitives = attempt["primitives"]
        elif "waypoints" in attempt:
            raw_primitives = [
                {"name": attempt.get("name", "pick_and_place"), "waypoints": attempt["waypoints"]}
            ]
        else:
            raise ValueError("PnP attempt needs 'waypoints' or 'primitives'")
        if not isinstance(raw_primitives, list) or not raw_primitives:
            raise ValueError("PnP primitives must be a non-empty list")

        primitives = []
        for primitive_index, raw in enumerate(raw_primitives):
            if not isinstance(raw, dict):
                raise ValueError("Each primitive must be a JSON object")
            name = str(raw.get("name", f"pnp_{primitive_index}"))
            raw_waypoints = raw.get("waypoints")
            if not isinstance(raw_waypoints, list) or not raw_waypoints:
                raise ValueError(f"Primitive {name!r} has no waypoints")
            waypoints = tuple(
                self._waypoint(item, f"{name}_{waypoint_index}")
                for waypoint_index, item in enumerate(raw_waypoints)
            )
            primitives.append(PnPPrimitive(name=name, waypoints=waypoints))
        metadata = dict(attempt.get("metadata") or {})
        return PnPAttemptPlan(primitives=tuple(primitives), metadata=metadata)

    def human_plan(
        self,
        context: PolicyContext,
        *,
        env: Any | None = None,
        env_cfg: Any | None = None,
    ) -> HumanAttemptPlan:
        del env, env_cfg
        attempt = self._attempt(context)
        actions = self._load_actions(attempt)
        raw_labels = attempt.get("phase_labels") or ()
        labels = tuple(str(label) for label in raw_labels)
        metadata = dict(attempt.get("metadata") or {})
        metadata.setdefault("action_frame", attempt.get("action_frame", "base_link"))
        if metadata["action_frame"] != "base_link":
            raise ValueError(
                "Human trajectories must contain RoboLab base_link absolute-IK "
                "actions; retarget EEF/video poses before collection"
            )
        return HumanAttemptPlan(actions=actions, phase_labels=labels, metadata=metadata)

    def _load_actions(self, attempt: dict[str, Any]) -> np.ndarray:
        if "actions" in attempt:
            return np.asarray(attempt["actions"], dtype=np.float32)
        raw_path = attempt.get("actions_file")
        if not raw_path:
            raise ValueError("Human attempt needs 'actions' or 'actions_file'")
        path = (self.base_dir / raw_path).resolve()
        if path.suffix == ".npy":
            return np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                key = str(attempt.get("actions_key", "actions"))
                if key not in data:
                    raise KeyError(f"{key!r} not found in {path}")
                return np.asarray(data[key], dtype=np.float32)
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            key = str(attempt.get("actions_key", "actions"))
            return np.asarray(data[key] if isinstance(data, dict) else data, dtype=np.float32)
        raise ValueError(f"Unsupported action trajectory format: {path.suffix}")
