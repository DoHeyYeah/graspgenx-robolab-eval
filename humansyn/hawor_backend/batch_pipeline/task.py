#!/usr/bin/env python3
"""Run one input task through depth, HaWoR MANO, and depth lift."""
from __future__ import annotations
import argparse,json,os,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import cv2,numpy as np
EGOS2_ROOT=Path(__file__).resolve().parents[2]; HAND_ROOT=EGOS2_ROOT/"hand_align"
if str(EGOS2_ROOT) not in sys.path: sys.path.insert(0,str(EGOS2_ROOT))
from humansyn.hawor_backend.depth_mano.archive import load_intrinsics
from humansyn.hawor_backend.depth_mano.sequence import DepthSequence
STAGES=("depth","mano","lift")
DEFAULT_HAWOR_PYTHON=Path(os.environ.get("HAWOR_PYTHON",sys.executable)); DEFAULT_DEPTH_PYTHON=Path(os.environ.get("DEPTH_PYTHON",sys.executable))
def now(): return datetime.now(timezone.utc).isoformat()
def atomic_json(path,data):
    tmp=path.with_suffix(path.suffix+".tmp"); tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n"); tmp.replace(path)
def video_info(path):
    cap=cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened(): raise RuntimeError(f"cannot open video {path}")
        width,height,frames=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=float(cap.get(cv2.CAP_PROP_FPS))
    finally: cap.release()
    if min(width,height,frames)<=0: raise ValueError(f"invalid video metadata: {width}x{height}, frames={frames}")
    return {"width":width,"height":height,"frames":frames,"fps":fps}
def valid_depth(path,source,backend,frames):
    try:
        seq=DepthSequence(path); return len(seq)==frames and Path(seq.manifest["input"]).resolve()==source.resolve() and seq.manifest["model"]["backend"]==backend
    except Exception: return False
def valid_mano(path,hand,frames,k):
    try:
        with np.load(path,allow_pickle=False) as a:
            keys=(f"{hand}_trans",f"{hand}_joints",f"{hand}_vertices","camera_intrinsics","camera_intrinsics_verified")
            return all(x in a for x in keys) and all(len(a[x])==frames for x in keys[:3]) and bool(a["camera_intrinsics_verified"].item()) and np.allclose(a["camera_intrinsics"],k,rtol=1e-6,atol=1e-6)
    except Exception: return False
def valid_lift(path,hand,frames,allow_zero):
    try:
        with np.load(path,allow_pickle=False) as a:
            keys=(f"{hand}_trans",f"{hand}_joints",f"{hand}_vertices",f"{hand}_lift_valid",f"{hand}_lift_sampled_depth_m",f"{hand}_lift_center_depth_m",f"{hand}_lift_wrist_average_radius_m",f"{hand}_lift_surface_to_center_offset","lift_camera_intrinsics")
            if not all(x in a for x in keys) or any(len(a[x])!=frames for x in keys[:-1]): return False
            return allow_zero or bool(np.count_nonzero(a[f"{hand}_lift_valid"]))
    except Exception: return False
def parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input_dir",type=Path); p.add_argument("output_dir",type=Path); p.add_argument("--video-name",default="video.mp4"); p.add_argument("--intrinsics-name",default="intrinsic.npy"); p.add_argument("--input-mano-name",default="all_hand_meshes.npz",help="reuse this input NPZ when present, otherwise run HaWoR"); p.add_argument("--hand",choices=("left","right"),default="right")
    p.add_argument("--hawor-python",type=Path,default=DEFAULT_HAWOR_PYTHON); p.add_argument("--depth-python",type=Path,default=DEFAULT_DEPTH_PYTHON); p.add_argument("--depth-backend",default="video-depth-anything",choices=("video-depth-anything","da3-metric")); p.add_argument("--checkpoint",type=Path); p.add_argument("--process-res",type=int,default=518); p.add_argument("--device",default="cuda")
    p.add_argument("--metric-reference-name",default="metric_reference.npy"); p.add_argument("--calibration-mask-name",default="calibration_mask.png"); p.add_argument("--reference-frame",type=int,default=0); p.add_argument("--patch-radius",type=int,default=2); p.add_argument("--depth-statistic",choices=("median","mean","center"),default="median"); p.add_argument("--min-depth",type=float,default=.05); p.add_argument("--max-depth",type=float,default=10.)
    p.add_argument("--object-mask-only",action="store_true")
    p.add_argument("--force",action="append",choices=STAGES,default=[]); p.add_argument("--dry-run",action="store_true"); p.add_argument("--keep-frames",action="store_true"); p.add_argument("--allow-zero-lift",action="store_true"); return p
def run_stage(name,command,run_it,dry,record,path):
    print(f"[{name}] {subprocess.list2cmdline(command)}",flush=True)
    if not run_it: record["stages"][name]={"status":"reused","time":now(),"command":command}; atomic_json(path,record); return
    if dry: record["stages"][name]={"status":"dry_run","time":now(),"command":command}; atomic_json(path,record); return
    record["stages"][name]={"status":"running","started_at":now(),"command":command}; atomic_json(path,record)
    try: subprocess.run(command,check=True,cwd=HAND_ROOT)
    except subprocess.CalledProcessError as e:
        record["stages"][name].update(status="failed",finished_at=now(),returncode=e.returncode); record["status"]="failed"; atomic_json(path,record); raise
    record["stages"][name].update(status="completed",finished_at=now()); atomic_json(path,record)
def main(argv=None):
    a=parser().parse_args(argv); inp=a.input_dir.resolve(); out=a.output_dir.resolve(); video=inp/a.video_name; k_path=inp/a.intrinsics_name
    if not inp.is_dir(): raise NotADirectoryError(inp)
    for path in (video,k_path,a.hawor_python,a.depth_python):
        if not path.is_file(): raise FileNotFoundError(path)
    info=video_info(video); k=load_intrinsics(k_path); out.mkdir(parents=True,exist_ok=True); forced=set(a.force); depth_dir=out/"depth"; generated_mano=out/"mano/all_hand_meshes.npz"; input_mano=inp/a.input_mano_name; mano=input_mano if input_mano.is_file() and "mano" not in forced else generated_mano; lifted=out/f"all_hand_meshes_{a.hand}_depth_lifted.npz"; manifest=out/"pipeline_manifest.json"
    record={"pipeline":"egos2_hand_align","status":"running","started_at":now(),"input_dir":str(inp),"output_dir":str(out),"inputs":{"video":str(video),"intrinsics":str(k_path),"video_info":info,"K":k.tolist()},"outputs":{"depth":str(depth_dir/"manifest.json"),"mano":str(mano),"lifted_mano":str(lifted)},"stages":{}}; atomic_json(manifest,record)
    depth_ok=valid_depth(depth_dir/"manifest.json",video,a.depth_backend,info["frames"]); depth_run="depth" in forced or not depth_ok
    depth_cmd=[str(a.depth_python),str(EGOS2_ROOT/"depth_estimation/infer_for_hand_align.py"),str(video),str(depth_dir),"--backend",a.depth_backend,"--device",a.device,"--process-res",str(a.process_res)]
    if a.checkpoint: depth_cmd += ["--checkpoint",str(a.checkpoint)]
    if depth_dir.exists() and any(depth_dir.iterdir()): depth_cmd.append("--overwrite")
    run_stage("depth",depth_cmd,depth_run,a.dry_run,record,manifest)
    if not a.dry_run and not valid_depth(depth_dir/"manifest.json",video,a.depth_backend,info["frames"]): raise RuntimeError("depth output validation failed")
    mano_ok=valid_mano(mano,a.hand,info["frames"],k); mano_run="mano" in forced or not mano_ok
    if mano == input_mano and not mano_ok: raise ValueError(f"input MANO exists but fails validation: {input_mano}")
    mano_cmd=[str(a.hawor_python),str(HAND_ROOT/"batch_pipeline/estimate_hands.py"),str(video),"--camera-intrinsics",str(k_path),"--output-dir",str(generated_mano.parent)]
    if a.keep_frames: mano_cmd.append("--keep-frames")
    if "mano" in forced: mano_cmd.append("--force")
    run_stage("mano",mano_cmd,mano_run,a.dry_run,record,manifest)
    if not a.dry_run and not valid_mano(mano,a.hand,info["frames"],k): raise RuntimeError("MANO output validation failed")
    lift_ok=valid_lift(lifted,a.hand,info["frames"],a.allow_zero_lift); lift_run="lift" in forced or depth_run or mano_run or not lift_ok
    lift_cmd=[str(a.hawor_python),str(HAND_ROOT/"batch_pipeline/lift_depth.py"),str(mano),str(depth_dir),str(k_path),str(lifted),"--hand",a.hand,"--reference-frame",str(a.reference_frame),"--patch-radius",str(a.patch_radius),"--depth-statistic",a.depth_statistic,"--min-depth",str(a.min_depth),"--max-depth",str(a.max_depth)]
    metric_ref,calib_mask=inp/a.metric_reference_name,inp/a.calibration_mask_name
    legacy=[inp/"ori_depth.npy",inp/"human_depth.npy",inp/"object_mask.png",inp/"human_mask.png"]
    if metric_ref.is_file(): lift_cmd += ["--metric-reference",str(metric_ref)]
    if calib_mask.is_file(): lift_cmd += ["--calibration-mask",str(calib_mask)]
    if not metric_ref.is_file() and all(p.is_file() for p in legacy): lift_cmd += ["--ori-depth",str(legacy[0]),"--human-depth",str(legacy[1]),"--object-mask",str(legacy[2]),"--human-mask",str(legacy[3])]
    if a.object_mask_only: lift_cmd.append("--object-mask-only")
    run_stage("lift",lift_cmd,lift_run,a.dry_run,record,manifest)
    if not a.dry_run and not valid_lift(lifted,a.hand,info["frames"],a.allow_zero_lift): raise RuntimeError("lift output validation failed or contains zero lifted frames")
    record["status"]="dry_run" if a.dry_run else "completed"; record["finished_at"]=now()
    if not a.dry_run:
        with np.load(lifted,allow_pickle=False) as z: record["lifted_frames"]=int(np.count_nonzero(z[f"{a.hand}_lift_valid"]))
    atomic_json(manifest,record); print(f"status: {record['status']}\nmanifest: {manifest}\nfinal: {lifted}"); return 0
if __name__=="__main__": raise SystemExit(main())
