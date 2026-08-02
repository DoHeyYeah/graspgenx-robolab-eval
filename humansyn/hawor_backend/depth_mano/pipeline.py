from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
from .archive import lift_archive, load_intrinsics
from .calibration import CalibratedDepthSequence, fit_inverse_depth
from .sequence import DepthSequence
EGOS2_ROOT=Path(__file__).resolve().parents[2]
DEFAULT_DEPTH_PYTHON=Path(os.environ.get("DEPTH_PYTHON",sys.executable))
DEFAULT_DEPTH_SCRIPT=EGOS2_ROOT/"depth_estimation/infer_for_hand_align.py"
def _load_frame(path,index=0):
    array=np.load(path,allow_pickle=False)
    if array.ndim==3: array=array[index]
    if array.ndim!=2: raise ValueError(f"reference must be HxW or TxHxW, got {array.shape}")
    return np.asarray(array)
def _load_mask(path):
    path=Path(path)
    mask=np.load(path,allow_pickle=False) if path.suffix.lower()==".npy" else cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.ndim!=2: raise ValueError(f"invalid mask: {path}")
    return mask>0
def _depth_manifest_matches(path,source,backend):
    try:
        data=json.loads(path.read_text()); return Path(data["input"]).resolve()==source.resolve() and data["model"]["backend"]==backend and bool(data["frames"])
    except (OSError,KeyError,ValueError,json.JSONDecodeError): return False
def build_parser():
    p=argparse.ArgumentParser(description="Depth inference -> optional relative calibration -> MANO wrist projection/lift")
    p.add_argument("source",type=Path,help="RGB image/directory/video"); p.add_argument("mano_results",type=Path); p.add_argument("intrinsics",type=Path); p.add_argument("output_dir",type=Path)
    p.add_argument("--hand",choices=("right","left"),default="right"); p.add_argument("--depth-backend",default="video-depth-anything",choices=("video-depth-anything","da3-metric")); p.add_argument("--depth-python",type=Path,default=DEFAULT_DEPTH_PYTHON); p.add_argument("--depth-script",type=Path,default=DEFAULT_DEPTH_SCRIPT); p.add_argument("--checkpoint",type=Path); p.add_argument("--device",default="cuda"); p.add_argument("--process-res",type=int,default=518); p.add_argument("--force-depth",action="store_true")
    p.add_argument("--metric-reference",type=Path,help="required for relative backend: HxW or TxHxW camera-z metres"); p.add_argument("--calibration-mask",type=Path,help="required for relative backend"); p.add_argument("--reference-frame",type=int,default=0); p.add_argument("--min-valid-pixels",type=int,default=100); p.add_argument("--robust-iterations",type=int,default=5)
    p.add_argument("--wrist-index",type=int,default=0); p.add_argument("--patch-radius",type=int,default=2); p.add_argument("--depth-statistic",choices=("median","mean","center"),default="median"); p.add_argument("--min-depth",type=float,default=0.05); p.add_argument("--max-depth",type=float,default=10.0)
    return p
def run(args):
    source=args.source.expanduser().resolve(); mano=args.mano_results.expanduser().resolve(); intrinsics_path=args.intrinsics.expanduser().resolve(); out=args.output_dir.expanduser().resolve(); depth_dir=out/"depth"; manifest=depth_dir/"manifest.json"
    for path in (source,mano,intrinsics_path):
        if not path.exists(): raise FileNotFoundError(path)
    out.mkdir(parents=True,exist_ok=True)
    if args.force_depth or not _depth_manifest_matches(manifest,source,args.depth_backend):
        command=[str(args.depth_python),str(args.depth_script),str(source),str(depth_dir),"--backend",args.depth_backend,"--device",args.device,"--process-res",str(args.process_res)]
        if args.checkpoint: command += ["--checkpoint",str(args.checkpoint)]
        if depth_dir.exists() and any(depth_dir.iterdir()): command.append("--overwrite")
        print("[depth]",subprocess.list2cmdline(command),flush=True); subprocess.run(command,check=True)
    else: print(f"[depth] reuse {manifest}",flush=True)
    sequence=DepthSequence(manifest); calibration_record=None
    if sequence.depth_type=="relative":
        if args.metric_reference is None or args.calibration_mask is None: raise ValueError("relative depth requires --metric-reference and --calibration-mask")
        if not 0<=args.reference_frame<len(sequence): raise IndexError("reference frame outside depth sequence")
        metric=_load_frame(args.metric_reference,args.reference_frame); mask=_load_mask(args.calibration_mask)
        calibration,valid,metrics=fit_inverse_depth(sequence[args.reference_frame],metric,mask,min_depth_m=args.min_depth,max_depth_m=args.max_depth,robust_iterations=args.robust_iterations,min_valid_pixels=args.min_valid_pixels)
        sequence=CalibratedDepthSequence(sequence,calibration); calibration_record={**calibration.to_dict(),"reference_frame":args.reference_frame,"metrics":metrics}
        (out/"depth_calibration.json").write_text(json.dumps(calibration_record,indent=2)+"\n")
    elif sequence.unit not in ("metre","meter","meters","m"):
        raise ValueError(f"metric backend has unexpected unit {sequence.unit!r}")
    k=load_intrinsics(intrinsics_path); lifted_path=out/f"{mano.stem}_{args.hand}_depth_lifted.npz"
    lifted_path,valid_count=lift_archive(mano,lifted_path,sequence,k,hand=args.hand,wrist_index=args.wrist_index,patch_radius=args.patch_radius,depth_statistic=args.depth_statistic,min_depth=args.min_depth,max_depth=args.max_depth)
    record={"source":str(source),"depth_manifest":str(manifest),"depth_type_before_calibration":DepthSequence(manifest).depth_type,"calibration":calibration_record,"mano_input":str(mano),"intrinsics":str(intrinsics_path),"hand":args.hand,"lifted_frames":valid_count,"mano_output":str(lifted_path)}
    pipeline_manifest=out/"depth_mano_manifest.json"; pipeline_manifest.write_text(json.dumps(record,indent=2)+"\n"); print(f"[lift] valid frames: {valid_count}; output: {lifted_path}"); return lifted_path
if __name__=="__main__": run(build_parser().parse_args())
