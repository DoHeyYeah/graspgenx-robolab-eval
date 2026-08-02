#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np
REPO_ROOT=Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path: sys.path.insert(0,str(REPO_ROOT))
from humansyn.hawor_backend.depth_mano.archive import lift_archive,load_intrinsics
from humansyn.hawor_backend.depth_mano.calibration import CalibratedDepthSequence,fit_inverse_depth
from humansyn.hawor_backend.depth_mano.sequence import DepthSequence
def frame(path,index):
    a=np.load(path,allow_pickle=False); a=a[index] if a.ndim==3 else a
    if a.ndim!=2: raise ValueError(f"reference must be HxW or TxHxW, got {a.shape}")
    return np.asarray(a)
def mask(path):
    a=np.load(path,allow_pickle=False) if path.suffix.lower()==".npy" else cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if a is None or a.ndim!=2: raise ValueError(f"invalid mask {path}")
    return a>0
def calibration_reference(a):
    if a.metric_reference is not None or a.calibration_mask is not None:
        if a.metric_reference is None or a.calibration_mask is None: raise ValueError("provide both --metric-reference and --calibration-mask")
        return frame(a.metric_reference,a.reference_frame),mask(a.calibration_mask),"direct_reference"
    legacy=(a.ori_depth,a.human_depth,a.object_mask,a.human_mask)
    if any(x is not None for x in legacy):
        if any(x is None for x in legacy): raise ValueError("legacy calibration requires ori/human depth and object/human mask")
        ori,human=frame(a.ori_depth,a.reference_frame),frame(a.human_depth,a.reference_frame); obj,person=mask(a.object_mask),mask(a.human_mask)
        if len({ori.shape,human.shape,obj.shape,person.shape})!=1: raise ValueError("legacy calibration arrays have different shapes")
        combined=np.zeros_like(ori,dtype=np.float32); combined[obj]=ori[obj]; combined[person]=human[person]
        return (ori,obj,"object_only") if a.object_mask_only else (combined,obj|person,"object_and_human")
    raise ValueError("relative depth requires direct reference/mask or the four legacy calibration inputs")
def build_parser():
    p=argparse.ArgumentParser(description="Calibrate depth when needed and lift a MANO archive")
    p.add_argument("mano",type=Path); p.add_argument("depth",type=Path); p.add_argument("intrinsics",type=Path); p.add_argument("output",type=Path); p.add_argument("--hand",choices=("left","right"),default="right")
    p.add_argument("--metric-reference",type=Path); p.add_argument("--calibration-mask",type=Path); p.add_argument("--ori-depth",type=Path); p.add_argument("--human-depth",type=Path); p.add_argument("--object-mask",type=Path); p.add_argument("--human-mask",type=Path); p.add_argument("--object-mask-only",action="store_true")
    p.add_argument("--reference-frame",type=int,default=0); p.add_argument("--min-valid-pixels",type=int,default=100); p.add_argument("--robust-iterations",type=int,default=5); p.add_argument("--wrist-index",type=int,default=0); p.add_argument("--patch-radius",type=int,default=2); p.add_argument("--depth-statistic",choices=("median","mean","center"),default="median"); p.add_argument("--min-depth",type=float,default=.05); p.add_argument("--max-depth",type=float,default=10.); return p
def main(argv=None):
    a=build_parser().parse_args(argv); sequence=DepthSequence(a.depth)
    if sequence.depth_type=="relative":
        metric,fit_mask,mode=calibration_reference(a); calibration,valid,metrics=fit_inverse_depth(sequence[a.reference_frame],metric,fit_mask,min_depth_m=a.min_depth,max_depth_m=a.max_depth,robust_iterations=a.robust_iterations,min_valid_pixels=a.min_valid_pixels); sequence=CalibratedDepthSequence(sequence,calibration)
        path=a.output.parent/"depth_calibration.json"; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps({**calibration.to_dict(),"mode":mode,"reference_frame":a.reference_frame,"metrics":metrics},indent=2)+"\n")
    elif sequence.unit not in ("metre","meter","meters","m"): raise ValueError(f"unexpected metric unit {sequence.unit!r}")
    output,count=lift_archive(a.mano,a.output,sequence,load_intrinsics(a.intrinsics),hand=a.hand,wrist_index=a.wrist_index,patch_radius=a.patch_radius,depth_statistic=a.depth_statistic,min_depth=a.min_depth,max_depth=a.max_depth)
    print(f"lifted frames: {count}/{len(sequence)}\noutput: {output}"); return 0
if __name__=="__main__": raise SystemExit(main())
