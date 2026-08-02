from __future__ import annotations
from collections.abc import Sequence
import numpy as np
def validate_intrinsics(intrinsics):
    k=np.asarray(intrinsics,np.float64)
    if k.shape!=(3,3) or not np.isfinite(k).all(): raise ValueError(f"intrinsics must be finite 3x3, got {k.shape}")
    if k[0,0]<=0 or k[1,1]<=0 or not np.allclose(k[2],[0,0,1],atol=1e-7): raise ValueError("invalid OpenCV pinhole intrinsics")
    if abs(k[0,1])>1e-7 or abs(k[1,0])>1e-7: raise ValueError("skewed intrinsics are unsupported")
    return k
def project_points(points,intrinsics):
    xyz=np.asarray(points,np.float64); k=validate_intrinsics(intrinsics)
    if xyz.shape[-1]!=3: raise ValueError("points must end in XYZ")
    uv=np.full(xyz.shape[:-1]+(2,),np.nan); valid=np.isfinite(xyz).all(-1)&(xyz[...,2]>0)
    uv[...,0][valid]=k[0,0]*xyz[...,0][valid]/xyz[...,2][valid]+k[0,2]; uv[...,1][valid]=k[1,1]*xyz[...,1][valid]/xyz[...,2][valid]+k[1,2]
    return uv
def unproject_pixels(pixels,z_depth,intrinsics):
    uv=np.asarray(pixels,np.float64); z=np.asarray(z_depth,np.float64); k=validate_intrinsics(intrinsics)
    if uv.shape[-1]!=2 or uv.shape[:-1]!=z.shape: raise ValueError("pixel/depth shapes mismatch")
    return np.stack(((uv[...,0]-k[0,2])*z/k[0,0],(uv[...,1]-k[1,2])*z/k[1,1],z),axis=-1)
def sample_depth_patch(depth,pixel_uv,*,radius=2,statistic="median",min_depth=0.05,max_depth=10.0):
    image=np.asarray(depth); uv=np.asarray(pixel_uv,float)
    if image.ndim!=2 or radius<0: raise ValueError("depth must be HxW and radius nonnegative")
    if uv.shape!=(2,) or not np.isfinite(uv).all(): return float("nan")
    u,v=np.rint(uv).astype(int); h,w=image.shape
    if not (0<=u<w and 0<=v<h): return float("nan")
    if statistic=="center":
        value=float(image[v,u]); return value if np.isfinite(value) and min_depth<=value<=max_depth else float("nan")
    values=np.asarray(image[max(0,v-radius):min(h,v+radius+1),max(0,u-radius):min(w,u+radius+1)],float).ravel(); values=values[np.isfinite(values)&(values>=min_depth)&(values<=max_depth)]
    if not len(values): return float("nan")
    if statistic=="median": return float(np.median(values))
    if statistic=="mean": return float(np.mean(values))
    raise ValueError(f"unknown statistic {statistic}")
