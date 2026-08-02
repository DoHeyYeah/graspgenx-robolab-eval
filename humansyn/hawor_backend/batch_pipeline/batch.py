#!/usr/bin/env python3
"""Batch multiple task directories through the complete hand-align pipeline."""
from __future__ import annotations
import argparse,json,os,subprocess,sys,threading
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
HAND_ROOT=Path(__file__).resolve().parents[1]; DEFAULT_RUNNER=Path(sys.executable); DEFAULT_HAWOR_PYTHON=Path(os.environ.get("HAWOR_PYTHON",sys.executable)); DEFAULT_DEPTH_PYTHON=Path(os.environ.get("DEPTH_PYTHON",sys.executable))
def now(): return datetime.now(timezone.utc).isoformat()
def discover_tasks(root,video_name,recursive):
    candidates=(p.parent for p in root.rglob(video_name)) if recursive else ([root] if (root/video_name).is_file() else (p for p in root.iterdir() if p.is_dir() and (p/video_name).is_file()))
    return sorted({p.resolve() for p in candidates},key=lambda p:str(p))
def task_key(root,task):
    rel=task.relative_to(root); return root.name if str(rel)=="." else rel.as_posix()
def parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input_root",type=Path); p.add_argument("output_root",type=Path); p.add_argument("--video-name",default="video.mp4"); p.add_argument("--intrinsics-name",default="intrinsic.npy"); p.add_argument("--input-mano-name",default="all_hand_meshes.npz"); p.add_argument("--recursive",action="store_true"); p.add_argument("--task",action="append",default=[],help="relative task path or directory name; repeat to filter")
    p.add_argument("--jobs",type=int,default=1,help="concurrent tasks; GPU memory usually requires 1"); p.add_argument("--runner-python",type=Path,default=DEFAULT_RUNNER); p.add_argument("--hawor-python",type=Path,default=DEFAULT_HAWOR_PYTHON); p.add_argument("--depth-python",type=Path,default=DEFAULT_DEPTH_PYTHON); p.add_argument("--depth-backend",default="video-depth-anything",choices=("video-depth-anything","da3-metric")); p.add_argument("--checkpoint",type=Path); p.add_argument("--device",default="cuda"); p.add_argument("--process-res",type=int,default=518); p.add_argument("--hand",choices=("left","right"),default="right")
    p.add_argument("--metric-reference-name",default="metric_reference.npy"); p.add_argument("--calibration-mask-name",default="calibration_mask.png"); p.add_argument("--reference-frame",type=int,default=0); p.add_argument("--patch-radius",type=int,default=2); p.add_argument("--depth-statistic",choices=("median","mean","center"),default="median"); p.add_argument("--min-depth",type=float,default=.05); p.add_argument("--max-depth",type=float,default=10.)
    p.add_argument("--object-mask-only",action="store_true")
    p.add_argument("--force",action="append",choices=("depth","mano","lift"),default=[]); p.add_argument("--dry-run",action="store_true"); p.add_argument("--keep-frames",action="store_true"); p.add_argument("--allow-zero-lift",action="store_true"); p.add_argument("--fail-fast",action="store_true"); return p
def command_for(a,task,out):
    cmd=[str(a.runner_python),str(HAND_ROOT/"batch_pipeline/task.py"),str(task),str(out),"--video-name",a.video_name,"--intrinsics-name",a.intrinsics_name,"--input-mano-name",a.input_mano_name,"--hand",a.hand,"--hawor-python",str(a.hawor_python),"--depth-python",str(a.depth_python),"--depth-backend",a.depth_backend,"--device",a.device,"--process-res",str(a.process_res),"--metric-reference-name",a.metric_reference_name,"--calibration-mask-name",a.calibration_mask_name,"--reference-frame",str(a.reference_frame),"--patch-radius",str(a.patch_radius),"--depth-statistic",a.depth_statistic,"--min-depth",str(a.min_depth),"--max-depth",str(a.max_depth)]
    if a.checkpoint: cmd += ["--checkpoint",str(a.checkpoint)]
    for stage in a.force: cmd += ["--force",stage]
    for flag,enabled in (("--dry-run",a.dry_run),("--keep-frames",a.keep_frames),("--object-mask-only",a.object_mask_only),("--allow-zero-lift",a.allow_zero_lift)): 
        if enabled: cmd.append(flag)
    return cmd
def main(argv=None):
    a=parser().parse_args(argv); root=a.input_root.resolve(); output=a.output_root.resolve()
    if not root.is_dir(): raise NotADirectoryError(root)
    if a.jobs<1: raise ValueError("--jobs must be >= 1")
    for p in (a.runner_python,a.hawor_python,a.depth_python):
        if not p.is_file(): raise FileNotFoundError(p)
    tasks=discover_tasks(root,a.video_name,a.recursive)
    if a.task:
        selected=set(a.task); tasks=[t for t in tasks if task_key(root,t) in selected or t.name in selected]
    if not tasks: raise ValueError(f"no task containing {a.video_name!r} found under {root}")
    output.mkdir(parents=True,exist_ok=True); lock=threading.Lock(); summary={"pipeline":"egos2_hand_align_batch","status":"running","started_at":now(),"input_root":str(root),"output_root":str(output),"task_count":len(tasks),"jobs":a.jobs,"tasks":{}}
    summary_path=output/"batch_manifest.json"
    def save():
        tmp=summary_path.with_suffix(".json.tmp"); tmp.write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n"); tmp.replace(summary_path)
    save()
    def execute(task):
        key=task_key(root,task); task_out=output/key; task_out.mkdir(parents=True,exist_ok=True); log=task_out/"batch.log"; cmd=command_for(a,task,task_out)
        with lock: summary["tasks"][key]={"status":"running","started_at":now(),"input":str(task),"output":str(task_out),"log":str(log),"command":cmd}; save(); print(f"[start] {key}",flush=True)
        with log.open("a",encoding="utf-8") as stream:
            stream.write(f"\n===== batch run {now()} =====\n{str(cmd)}\n")
            stream.flush()
            result=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,text=True)
        status=("dry_run" if a.dry_run else "completed") if result.returncode==0 else "failed"
        with lock: summary["tasks"][key].update(status=status,finished_at=now(),returncode=result.returncode); save(); print(f"[{status}] {key} (log: {log})",flush=True)
        return key,result.returncode
    failures=[]
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures={pool.submit(execute,t):t for t in tasks}
        for future in as_completed(futures):
            key,code=future.result()
            if code: failures.append(key)
            if code and a.fail_fast:
                for pending in futures: pending.cancel()
                break
    summary["finished_at"]=now(); summary["failed_tasks"]=failures; summary["status"]="failed" if failures else ("dry_run" if a.dry_run else "completed"); save()
    print(f"batch status: {summary['status']}\nsummary: {summary_path}\ncompleted: {len(tasks)-len(failures)}/{len(tasks)}")
    return 1 if failures else 0
if __name__=="__main__": raise SystemExit(main())
