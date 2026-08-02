from __future__ import annotations
from dataclasses import asdict, dataclass
import numpy as np


class InvalidCalibrationError(ValueError):
    """The fitted inverse-depth mapping is finite but physically invalid."""

    def __init__(self, a: float, b: float) -> None:
        self.a = float(a)
        self.b = float(b)
        super().__init__(f"invalid calibration a={self.a}, b={self.b}")


@dataclass(frozen=True)
class Calibration:
    a: float
    b: float
    min_depth_m: float = 0.05
    max_depth_m: float = 10.0
    formula: str = "metric_depth = 1 / (a * relative_depth + b)"
    def apply(self, relative):
        r=np.asarray(relative, np.float64)
        if not np.isfinite(r).all(): raise ValueError("relative depth contains NaN/Inf")
        inv=np.clip(self.a*r+self.b, 1/self.max_depth_m, 1/self.min_depth_m)
        return (1/inv).astype(np.float32)
    def to_dict(self): return asdict(self)
def fit_inverse_depth(relative, metric, mask, *, min_depth_m=0.05, max_depth_m=10.0, robust_iterations=5, min_valid_pixels=100):
    r=np.asarray(relative); d=np.asarray(metric); m=np.asarray(mask, bool)
    if r.shape != d.shape or r.shape != m.shape: raise ValueError(f"relative, metric and mask shapes differ: {r.shape}, {d.shape}, {m.shape}")
    valid=m & np.isfinite(r) & np.isfinite(d) & (r>0) & (d>=min_depth_m) & (d<=max_depth_m)
    if int(valid.sum()) < min_valid_pixels: raise ValueError(f"only {valid.sum()} calibration pixels; need {min_valid_pixels}")
    x=r[valid].astype(np.float64); y=1/d[valid].astype(np.float64); design=np.column_stack((x,np.ones_like(x)))
    if np.linalg.matrix_rank(design)<2: raise ValueError("relative depth has insufficient variation")
    p=np.linalg.lstsq(design,y,rcond=None)[0]
    for _ in range(robust_iterations):
        residual=y-design@p; center=np.median(residual); sigma=1.4826*np.median(np.abs(residual-center))
        if not np.isfinite(sigma) or sigma<=1e-12: break
        delta=1.345*sigma; absolute=np.abs(residual); weights=np.ones_like(absolute); out=absolute>delta; weights[out]=delta/absolute[out]; root=np.sqrt(weights)
        p=np.linalg.lstsq(design*root[:,None],y*root,rcond=None)[0]
    a,b=map(float,p)
    if not np.isfinite(a) or not np.isfinite(b): raise ValueError(f"non-finite calibration a={a}, b={b}")
    if a<=0: raise InvalidCalibrationError(a,b)
    calibrated=Calibration(a,b,min_depth_m,max_depth_m); pred=calibrated.apply(r); pv,tv=pred[valid].astype(float),d[valid].astype(float)
    metrics={"pixels":int(valid.sum()),"abs_rel":float(np.mean(np.abs(pv-tv)/tv)),"rmse_m":float(np.sqrt(np.mean((pv-tv)**2)))}
    return calibrated, valid, metrics
class CalibratedDepthSequence:
    depth_type, unit = "metric", "metre"
    def __init__(self, source, calibration): self.source, self.calibration=source,calibration
    def __len__(self): return len(self.source)
    def __getitem__(self,index): return self.calibration.apply(self.source[index])
    @property
    def source_indices(self): return self.source.source_indices
