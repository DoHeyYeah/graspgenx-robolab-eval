from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
import numpy as np
DepthType = Literal["metric", "relative"]
@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    source_path: Path
    source_index: int
    timestamp_sec: float | None = None
@dataclass
class DepthPrediction:
    """HxW float32 depth. Metric values are metres; relative values have no physical unit."""
    depth: np.ndarray
    depth_type: DepthType
    valid_mask: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
class DepthBackend(ABC):
    name: str
    depth_type: DepthType
    preferred_batch_size: int = 1
    requires_full_sequence: bool = False
    @abstractmethod
    def prepare(self) -> None: ...
    @abstractmethod
    def infer_frame(self, rgb: np.ndarray) -> DepthPrediction: ...
    def infer_frames(self, rgbs: list[np.ndarray]) -> list[DepthPrediction]:
        """Override for clip-based temporal models such as Video Depth Anything."""
        return [self.infer_frame(rgb) for rgb in rgbs]
    @abstractmethod
    def describe(self) -> dict[str, Any]: ...
