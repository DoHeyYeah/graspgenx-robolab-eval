from __future__ import annotations
from pathlib import Path
import numpy as np
from .lift import lift_mano_sequence
from .wrist_cross_section import wrist_cross_sections_from_betas
def load_intrinsics(path):
    path=Path(path); data=np.load(path,allow_pickle=False) if path.suffix.lower() in (".npy",".npz") else np.loadtxt(path)
    if isinstance(data,np.lib.npyio.NpzFile):
        keys=[k for k in ("K","camera_intrinsics","intrinsics") if k in data]
        if len(keys)!=1: raise KeyError(f"cannot identify intrinsics in {path}")
        data=data[keys[0]]
    return np.asarray(data,np.float64)
def fill_invalid_hand_frames(payload,hand):
    valid_key=f"{hand}_valid"
    if valid_key not in payload: return np.zeros(len(payload[f"{hand}_trans"]),bool)
    valid=np.asarray(payload[valid_key],bool)
    if valid.ndim==0:
        # *_valid is one whole-video scalar. Never fill a globally invalid hand.
        filled=np.zeros(len(payload[f"{hand}_trans"]),bool)
        payload[f"{hand}_temporal_filled"]=filled
        return filled
    if valid.ndim!=1:
        raise ValueError(f"{valid_key} must be one-dimensional")
    if not valid.any():
        # A never-observed hand must remain globally absent downstream.
        filled=np.zeros_like(valid)
        payload[f"{hand}_temporal_filled"]=filled
        return filled
    filled=~valid; valid_indices=np.flatnonzero(valid); frame_axis=np.arange(len(valid))
    for key,value in list(payload.items()):
        array=np.asarray(value)
        if not key.startswith(f"{hand}_") or key==valid_key or array.ndim==0:
            continue
        if len(array)!=len(valid) or not np.issubdtype(array.dtype,np.floating):
            continue
        output=array.copy(); flat=output.reshape(len(valid),-1)
        for column in range(flat.shape[1]):
            flat[filled,column]=np.interp(frame_axis[filled],valid_indices,flat[valid,column])
        payload[key]=output
    payload[f"{hand}_temporal_filled"]=filled
    return filled
def lift_archive(input_path,output_path,depth,intrinsics,*,hand="right",wrist_index=0,patch_radius=2,depth_statistic="median",min_depth=0.05,max_depth=10.0):
    with np.load(input_path,allow_pickle=False) as archive: payload={k:archive[k] for k in archive.files}
    fill_invalid_hand_frames(payload,hand)
    trans_key,joints_key,vertices_key=f"{hand}_trans",f"{hand}_joints",f"{hand}_vertices"
    for key in (trans_key,joints_key):
        if key not in payload: raise KeyError(f"missing {key!r}; available={sorted(payload)}")
    global_valid=np.asarray(payload.get(f"{hand}_valid",True),bool)
    if global_valid.shape==() and not bool(global_valid.item()):
        t=len(payload[trans_key]); prefix=f"{hand}_lift_"
        payload[f"{trans_key}_before_lift"]=payload[trans_key].copy()
        payload[prefix+"valid"]=np.zeros(t,bool)
        payload[prefix+"filled"]=np.zeros(t,bool)
        payload[prefix+"wrist_uv"]=np.full((t,2),np.nan,np.float32)
        payload[prefix+"sampled_depth_m"]=np.full(t,np.nan,np.float32)
        payload[prefix+"target_wrist"]=np.full((t,3),np.nan,np.float32)
        payload[prefix+"translation_delta"]=np.zeros((t,3),np.float32)
        payload[prefix+"depth_frame_index"]=np.full(t,-1,np.int32)
        payload["lift_camera_intrinsics"]=np.asarray(intrinsics,np.float32)
        payload[prefix+"center_depth_m"]=np.full(t,np.nan,np.float32)
        payload[prefix+"surface_to_center_offset"]=np.full((t,3),np.nan,np.float32)
        payload[prefix+"wrist_average_diameter_m"]=np.full(t,np.nan,np.float32)
        payload[prefix+"wrist_average_radius_m"]=np.full(t,np.nan,np.float32)
        payload[prefix+"wrist_cross_section_point_count"]=np.zeros(t,np.int32)
        payload[prefix+"surface_to_center_mode"]=np.asarray("camera_ray_mean_radius")
        output_path=Path(output_path)
        output_path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(output_path,**payload)
        return output_path,0
    vertices=payload.get(vertices_key); frame_key=f"{hand}_frame_indices"; frame_indices=payload.get(frame_key,np.arange(len(payload[trans_key])))
    beta_key=f"{hand}_beta" if f"{hand}_beta" in payload else f"{hand}_betas"
    rotation_key=f"{hand}_rot"
    for key in (beta_key,rotation_key):
        if key not in payload: raise KeyError(f"wrist-center correction requires {key!r}")
    wrist_sections=wrist_cross_sections_from_betas(payload[beta_key],side=hand)
    result=lift_mano_sequence(payload[trans_key],payload[joints_key],depth,intrinsics,vertices=vertices,wrist_index=wrist_index,mano_frame_indices=frame_indices,patch_radius=patch_radius,depth_statistic=depth_statistic,min_depth=min_depth,max_depth=max_depth,wrist_cross_sections=wrist_sections,root_rotations=payload[rotation_key])
    payload[f"{trans_key}_before_lift"]=payload[trans_key].copy(); payload[trans_key]=result.translation.astype(payload[trans_key].dtype,copy=False); payload[joints_key]=result.joints.astype(payload[joints_key].dtype,copy=False)
    if vertices is not None: payload[vertices_key]=result.vertices.astype(vertices.dtype,copy=False)
    prefix=f"{hand}_lift_"; payload[prefix+"valid"]=result.valid; payload[prefix+"filled"]=result.filled; payload[prefix+"wrist_uv"]=result.wrist_uv.astype(np.float32); payload[prefix+"sampled_depth_m"]=result.sampled_depth.astype(np.float32); payload[prefix+"target_wrist"]=result.target_wrist.astype(np.float32); payload[prefix+"translation_delta"]=result.delta.astype(np.float32); payload[prefix+"depth_frame_index"]=result.depth_frame_index.astype(np.int32); payload["lift_camera_intrinsics"]=np.asarray(intrinsics,np.float32)
    payload[prefix+"center_depth_m"]=result.center_depth.astype(np.float32)
    payload[prefix+"surface_to_center_offset"]=result.center_offset.astype(np.float32)
    payload[prefix+"wrist_average_diameter_m"]=result.wrist_diameter.astype(np.float32)
    payload[prefix+"wrist_average_radius_m"]=(result.wrist_diameter/2).astype(np.float32)
    payload[prefix+"wrist_cross_section_point_count"]=result.wrist_cross_section_points.astype(np.int32)
    payload[prefix+"surface_to_center_mode"]=np.asarray("camera_ray_mean_radius")
    output_path=Path(output_path); output_path.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(output_path,**payload)
    return output_path,int(result.valid.sum())
