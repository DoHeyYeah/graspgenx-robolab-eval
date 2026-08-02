"""Temporal relative-depth backend using Video Depth Anything Large."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from humansyn.depth.contracts import DepthBackend, DepthPrediction
from humansyn.paths import CHECKPOINT_ROOT, PACKAGE_ROOT


DEFAULT_CHECKPOINT = CHECKPOINT_ROOT / "video_depth_anything_vitl.pth"
DEFAULT_VDA_ROOT = PACKAGE_ROOT / "vendor"


class VideoDepthAnythingBackend(DepthBackend):
    """Run VDA on one complete clip and return temporally aligned relative depth."""

    name = "video-depth-anything"
    depth_type = "relative"
    requires_full_sequence = True

    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        device: str = "cuda",
        process_res: int = 518,
        source_root: str | Path = DEFAULT_VDA_ROOT,
        fp32: bool = False,
    ) -> None:
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.device = device
        self.process_res = int(process_res)
        self.source_root = Path(source_root).expanduser().resolve()
        self.fp32 = bool(fp32)
        self._model: Any | None = None

    def prepare(self) -> None:
        if self._model is not None:
            return
        if self.process_res < 14:
            raise ValueError("VDA process_res must be at least 14")
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"VDA checkpoint not found: {self.checkpoint}")
        module = self.source_root / "video_depth_anything/video_depth.py"
        utility = self.source_root / "video_depth_utils/util.py"
        if not module.is_file() or not utility.is_file():
            raise FileNotFoundError(
                "Video Depth Anything source not found under "
                f"{self.source_root}; set VDA_ROOT to its repository root"
            )

        import torch

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for VDA but unavailable")
        if str(self.source_root) not in sys.path:
            sys.path.insert(0, str(self.source_root))
        import humansyn.vendor.video_depth_utils as copied_utils
        sys.modules.setdefault("utils", copied_utils)
        from video_depth_anything.video_depth import VideoDepthAnything

        config = {
            "encoder": "vitl",
            "features": 256,
            "out_channels": [256, 512, 1024, 1024],
            "metric": False,
        }
        model = VideoDepthAnything(**config)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        self._model = model.to(self.device).eval()

    def infer_frame(self, rgb: np.ndarray) -> DepthPrediction:
        raise RuntimeError("Video Depth Anything must run on the complete frame sequence")

    def infer_frames(self, rgbs: list[np.ndarray]) -> list[DepthPrediction]:
        if self._model is None:
            raise RuntimeError("backend is not prepared")
        if not rgbs:
            return []
        shapes = {np.asarray(rgb).shape for rgb in rgbs}
        if len(shapes) != 1:
            raise ValueError(f"VDA frames must share one shape, got {shapes}")
        frames = np.stack([np.asarray(rgb, dtype=np.uint8) for rgb in rgbs])
        depths, _ = self._model.infer_video_depth(
            frames,
            target_fps=-1,
            input_size=self.process_res,
            device=self.device,
            fp32=self.fp32,
        )
        if depths.shape[0] != len(rgbs):
            raise RuntimeError(
                f"VDA returned {depths.shape[0]} depths for {len(rgbs)} frames"
            )
        return [
            DepthPrediction(
                np.asarray(depth, dtype=np.float32),
                "relative",
                metadata={"unit": "relative", "temporal_model": True},
            )
            for depth in depths
        ]

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "depth_type": self.depth_type,
            "unit": "relative",
            "model_name": "video-depth-anything-large",
            "checkpoint": str(self.checkpoint),
            "source_root": str(self.source_root),
            "device": self.device,
            "process_res": self.process_res,
            "frame_mode": "full_temporal_sequence",
        }

