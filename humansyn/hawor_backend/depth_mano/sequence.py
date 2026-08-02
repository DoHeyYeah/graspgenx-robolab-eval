from __future__ import annotations
import json
from pathlib import Path
import numpy as np
class DepthSequence:
    """Validated lazy reader for depth_estimation manifest output."""
    def __init__(self, source: str | Path):
        source=Path(source).expanduser().resolve(); self.root=source if source.is_dir() else source.parent
        manifest_path=self.root/"manifest.json" if source.is_dir() else source
        if manifest_path.suffix == ".npy":
            self.manifest=None; self.array=np.load(manifest_path, mmap_mode="r", allow_pickle=False)
            if self.array.ndim == 2: self.array=self.array[None]
            if self.array.ndim != 3: raise ValueError(f"depth array must be [T,H,W], got {self.array.shape}")
            self.depth_type="metric"; self.unit="metre"; self.records=None; return
        data=json.loads(manifest_path.read_text(encoding="utf-8")); records=data.get("frames", [])
        if not records: raise ValueError(f"manifest contains no frames: {manifest_path}")
        depth_type=data.get("model", {}).get("depth_type")
        if depth_type not in ("metric", "relative"): raise ValueError(f"invalid depth_type {depth_type!r}")
        self.manifest=data; self.array=None; self.records=records; self.depth_type=depth_type; self.unit=data.get("model", {}).get("unit")
    def __len__(self): return len(self.array) if self.array is not None else len(self.records)
    def __getitem__(self, index):
        if self.array is not None: frame=np.asarray(self.array[index], np.float32)
        else: frame=np.load(self.root/self.records[index]["depth_npy"], allow_pickle=False).astype(np.float32, copy=False)
        if frame.ndim != 2 or not np.isfinite(frame).all(): raise ValueError(f"invalid depth frame {index}: {frame.shape}")
        return frame
    @property
    def source_indices(self):
        if self.records is None: return np.arange(len(self), dtype=np.int64)
        return np.asarray([r["source_index"] for r in self.records], dtype=np.int64)
