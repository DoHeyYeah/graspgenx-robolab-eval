"""Dependency-light public data contracts used by every controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class PolicyContext:
    """Episode context passed to a controller before its first action."""

    task_name: str
    category: str
    attempt_index: int
    seed: int
    instruction: str = ""
    action_dim: int = 8
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyStep:
    """One action plus provenance used in the collection attempt log."""

    action: np.ndarray
    phase: str
    primitive_index: int = 0
    program_exhausted: bool = False

    def __post_init__(self) -> None:
        action = np.asarray(self.action, dtype=np.float32)
        if action.ndim != 1:
            raise ValueError(f"Action must be 1-D, got shape {action.shape}")
        if not np.isfinite(action).all():
            raise ValueError("Action contains NaN or infinity")
        object.__setattr__(self, "action", action)
