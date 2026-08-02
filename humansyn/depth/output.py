from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from humansyn.depth.contracts import DepthPrediction, Frame
class DepthOutputWriter:
    def __init__(self, root: Path, *, save_depth_png=True, save_visualization=False, overwrite=False):
        self.root = root
        if root.exists() and any(root.iterdir()) and not overwrite: raise FileExistsError(f"non-empty output: {root}; use --overwrite")
        self.npy_dir, self.png_dir, self.vis_dir = root/"depth_npy", root/"depth_mm", root/"depth_vis"
        self.npy_dir.mkdir(parents=True, exist_ok=True); self.save_depth_png = save_depth_png; self.save_visualization = save_visualization
        if save_depth_png: self.png_dir.mkdir(parents=True, exist_ok=True)
        if save_visualization: self.vis_dir.mkdir(parents=True, exist_ok=True)
    @staticmethod
    def _visualize(depth, valid):
        out = np.zeros((*depth.shape, 3), np.uint8)
        if not np.any(valid): return out
        lo, hi = np.percentile(depth[valid], [2, 98]); hi = max(hi, lo + 1e-6)
        out = cv2.applyColorMap((np.clip((depth-lo)/(hi-lo), 0, 1)*255).astype(np.uint8), cv2.COLORMAP_TURBO); out[~valid] = 0
        return out
    def write(self, n: int, frame: Frame, pred: DepthPrediction) -> dict[str, Any]:
        depth = np.asarray(pred.depth, np.float32)
        if depth.ndim != 2: raise ValueError(f"expected HxW depth, got {depth.shape}")
        valid = pred.valid_mask if pred.valid_mask is not None else np.isfinite(depth) & ((depth > 0) if pred.depth_type == "metric" else True)
        name = f"{n:06d}"; npy = self.npy_dir/f"{name}.npy"; np.save(npy, depth, allow_pickle=False)
        values = depth[valid]
        rec = {"output_index": n, "source_index": frame.source_index, "source_name": frame.source_path.name, "timestamp_sec": frame.timestamp_sec, "depth_npy": str(npy.relative_to(self.root)), "shape": list(depth.shape), "depth_type": pred.depth_type, "metadata": pred.metadata, "valid_pixels": int(values.size)}
        if values.size: rec.update(valid_min=float(values.min()), valid_max=float(values.max()), valid_median=float(np.median(values)))
        if self.save_depth_png and pred.depth_type == "metric":
            mm = np.zeros(depth.shape, np.uint16); mm[valid] = np.clip(np.rint(depth[valid]*1000), 1, 65535).astype(np.uint16)
            p = self.png_dir/f"{name}.png"
            if not cv2.imwrite(str(p), mm): raise RuntimeError(f"failed to write {p}")
            rec.update(depth_png=str(p.relative_to(self.root)), depth_png_unit="millimetre")
        if self.save_visualization:
            p = self.vis_dir/f"{name}.png"
            if not cv2.imwrite(str(p), self._visualize(depth, valid)): raise RuntimeError(f"failed to write {p}")
            rec["visualization"] = str(p.relative_to(self.root))
        return rec
    def write_manifest(self, data):
        tmp, final = self.root/"manifest.json.tmp", self.root/"manifest.json"
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"); tmp.replace(final); return final
