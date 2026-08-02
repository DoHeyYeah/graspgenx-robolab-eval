from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .geometry import project_points, sample_depth_patch, unproject_pixels, validate_intrinsics
from .wrist_cross_section import mean_radius_center_offset
@dataclass(frozen=True)
class LiftResult:
    translation: np.ndarray
    joints: np.ndarray
    vertices: np.ndarray | None
    delta: np.ndarray
    wrist_uv: np.ndarray
    sampled_depth: np.ndarray
    target_wrist: np.ndarray
    center_depth: np.ndarray
    center_offset: np.ndarray
    wrist_diameter: np.ndarray
    wrist_cross_section_points: np.ndarray
    valid: np.ndarray
    filled: np.ndarray
    depth_frame_index: np.ndarray

def lift_mano_sequence(translation,joints,depth,intrinsics,*,vertices=None,wrist_index=0,mano_frame_indices=None,patch_radius=2,depth_statistic="median",min_depth=0.05,max_depth=10.0,wrist_cross_sections=None,root_rotations=None):
    """Project MANO wrist, sample camera-z depth, and translate all MANO geometry."""
    trans=np.asarray(translation); joints_in=np.asarray(joints); verts=None if vertices is None else np.asarray(vertices)
    if trans.ndim!=2 or trans.shape[1]!=3: raise ValueError(f"translation must be [T,3], got {trans.shape}")
    if joints_in.ndim!=3 or joints_in.shape[0]!=len(trans) or joints_in.shape[-1]!=3: raise ValueError(f"joints must be [T,J,3], got {joints_in.shape}")
    if verts is not None and (verts.ndim!=3 or verts.shape[0]!=len(trans) or verts.shape[-1]!=3): raise ValueError(f"vertices must be [T,V,3], got {verts.shape}")
    if getattr(depth,"depth_type",None)!="metric": raise ValueError("lift requires metric camera-z depth")
    k=validate_intrinsics(intrinsics); t=len(trans); mano_indices=np.arange(t) if mano_frame_indices is None else np.asarray(mano_frame_indices,np.int64)
    if mano_indices.shape!=(t,): raise ValueError("mano_frame_indices must have shape [T]")
    use_wrist_center=wrist_cross_sections is not None or root_rotations is not None
    if use_wrist_center and (wrist_cross_sections is None or root_rotations is None): raise ValueError("wrist_cross_sections and root_rotations must be provided together")
    rotations=None if root_rotations is None else np.asarray(root_rotations,np.float64)
    if use_wrist_center and (len(wrist_cross_sections)!=t or rotations.shape!=(t,3)): raise ValueError("wrist correction inputs must match frame count")
    depth_lookup={int(source):i for i,source in enumerate(np.asarray(depth.source_indices))}
    trans_out=trans.copy(); joints_out=joints_in.copy(); verts_out=None if verts is None else verts.copy()
    delta=np.zeros((t,3),np.float64); uv=np.full((t,2),np.nan); sampled=np.full(t,np.nan); target=np.full((t,3),np.nan); valid=np.zeros(t,bool); depth_indices=np.full(t,-1,np.int64)
    center_depth=np.full(t,np.nan); center_offset=np.zeros((t,3),np.float64)
    wrist_diameter=np.full(t,np.nan) if not use_wrist_center else np.asarray([section.average_diameter_m for section in wrist_cross_sections],np.float64)
    section_points=np.zeros(t,np.int32) if not use_wrist_center else np.asarray([len(section.points) for section in wrist_cross_sections],np.int32)
    wrists=np.asarray(joints_in[:,wrist_index],np.float64)
    for i,source_index in enumerate(mano_indices):
        depth_i=depth_lookup.get(int(source_index))
        if depth_i is None or not np.isfinite(wrists[i]).all() or wrists[i,2]<=0: continue
        depth_indices[i]=depth_i; uv[i]=project_points(wrists[i:i+1],k)[0]
        z=sample_depth_patch(depth[depth_i],uv[i],radius=patch_radius,statistic=depth_statistic,min_depth=min_depth,max_depth=max_depth)
        if not np.isfinite(z): continue
        surface_target=unproject_pixels(uv[i:i+1],np.array([z]),k)[0]
        if use_wrist_center: center_offset[i]=mean_radius_center_offset(wrist_cross_sections[i],rotations[i],uv[i],k)
        target[i]=surface_target+center_offset[i]
        center_depth[i]=target[i,2]
        delta[i]=target[i]-wrists[i]
        if not np.isfinite(delta[i]).all(): delta[i]=0; continue
        sampled[i]=z; valid[i]=True; trans_out[i]=trans[i]+delta[i]; joints_out[i]=joints_in[i]+delta[i]
        if verts_out is not None: verts_out[i]=verts[i]+delta[i]
    filled=np.zeros(t,bool)
    valid_indices=np.flatnonzero(valid)
    if len(valid_indices):
        filled=~valid
        frame_axis=np.arange(t)
        for axis in range(3):
            delta[filled,axis]=np.interp(frame_axis[filled],valid_indices,delta[valid,axis])
            center_offset[filled,axis]=np.interp(frame_axis[filled],valid_indices,center_offset[valid,axis])
        trans_out[filled]=trans[filled]+delta[filled]
        joints_out[filled]=joints_in[filled]+delta[filled,None,:]
        target[filled]=wrists[filled]+delta[filled]
        center_depth[filled]=target[filled,2]
        if verts_out is not None:
            verts_out[filled]=verts[filled]+delta[filled,None,:]
    return LiftResult(
        trans_out,joints_out,verts_out,delta,uv,sampled,target,center_depth,center_offset,wrist_diameter,section_points,valid,filled,depth_indices
    )
