#!/usr/bin/env python3
"""Video-first GraspGenX rule-based evaluation for one RoboLab task.

The first supported target is BananaInBowlTask.  The script intentionally uses
IsaacLab DifferentialIKController instead of cuRobo so that grasp generation,
frame conversion, and task success can be debugged independently.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="BananaInBowlTask")
parser.add_argument("--top-k", type=int, default=5)
parser.add_argument("--output-dir", default=None)
parser.add_argument("--save-video", action="store_true", default=True)
parser.add_argument("--approach-dist", type=float, default=0.08)
parser.add_argument("--lift-height", type=float, default=0.15)
parser.add_argument("--steps-per-phase", type=int, default=50)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch
import yaml
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import subtract_frame_transforms

from robolab.constants import PACKAGE_DIR, set_output_dir
from robolab.core.environments.runtime import create_env, end_episode
from robolab.core.observations.observation_utils import unpack_image_obs
from robolab.core.utils.video_utils import VideoWriter
from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs

auto_register_droid_envs()


def mat_from_pose(pos, quat_wxyz):
    t = np.eye(4, dtype=np.float32)
    t[:3, :3] = Rotation.from_quat(np.asarray(quat_wxyz)[[1, 2, 3, 0]]).as_matrix()
    t[:3, 3] = np.asarray(pos, dtype=np.float32)
    return t


def find_object(env):
    excluded = {"robot", "table", "bin", "bowl", "wall", "floor", "ground"}
    # Prefer task semantics and articulated rigid objects over static scene items.
    candidates = []
    for name, obj in env.scene.rigid_objects.items():
        lname = name.lower()
        if any(x in lname for x in excluded):
            continue
        if not hasattr(obj, "data") or not hasattr(obj.data, "root_pos_w"):
            continue
        candidates.append((name, obj))
    if not candidates:
        raise RuntimeError("object_not_found: no non-static rigid object in env.scene")
    name, obj = candidates[0]
    pos = obj.data.root_pos_w[0].detach().cpu().numpy()
    quat = obj.data.root_quat_w[0].detach().cpu().numpy()
    # IsaacLab asset configs use regex-like env paths (env_.*/...).  Resolve
    # the first parallel environment to a concrete USD prim for stage access.
    prim_path = str(obj.cfg.prim_path)
    prim_path = prim_path.replace("env_.*/", "env_0/")
    return name, prim_path, mat_from_pose(pos, quat), obj


def export_mesh(stage, prim_path, output_path):
    """Export descendant USD meshes into one OBJ in the object's local frame."""
    root = stage.GetPrimAtPath(prim_path)
    if not root or not root.IsValid():
        raise RuntimeError(f"object_not_found: invalid USD prim {prim_path}")
    xform_cache = UsdGeom.XformCache()
    root_world = xform_cache.GetLocalToWorldTransform(root)
    inv_root = root_world.GetInverse()
    vertices, faces = [], []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not points or not counts or not indices:
            continue
        local = xform_cache.GetLocalToWorldTransform(prim)
        rel = local * inv_root
        base = len(vertices)
        for p in points:
            q = rel.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
            vertices.append((q[0], q[1], q[2]))
        cursor = 0
        for n in counts:
            poly = [base + int(i) for i in indices[cursor:cursor + int(n)]]
            cursor += int(n)
            for j in range(1, len(poly) - 1):
                faces.append((poly[0] + 1, poly[j] + 1, poly[j + 1] + 1))
    if not vertices or not faces:
        raise RuntimeError(f"No mesh geometry found below {prim_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        for v in vertices:
            f.write(f"v {v[0]:.8g} {v[1]:.8g} {v[2]:.8g}\n")
        for a, b, c in faces:
            f.write(f"f {a} {b} {c}\n")
    return len(vertices), len(faces)


def generate_grasps(mesh_path, yaml_path):
    uv = os.path.expanduser("~/.local/bin/uv")
    if not os.path.exists(uv):
        uv = "uv"
    cmd = [uv, "run", "--no-sync", "python", "scripts/demo_object_mesh.py",
           "--mesh_file", str(mesh_path), "--mesh_scale", "1.0",
           "--gripper_name", "franka_panda", "--grasp_threshold", "-1.0",
           "--return_topk", "--topk_num_grasps", "100", "--no-visualization",
           "--output_file", str(yaml_path)]
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=os.path.expanduser("~/GraspGenX"), text=True,
                          capture_output=True)
    elapsed = time.perf_counter() - started
    if proc.returncode != 0:
        raise RuntimeError("grasp_generation_failed\n" + proc.stdout[-4000:] + proc.stderr[-4000:])
    with open(yaml_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    grasps = []
    for key, g in (data.get("grasps") or {}).items():
        ori = g["orientation"]
        grasps.append({"id": key, "position": np.asarray(g["position"], np.float32),
                       "quat": np.asarray([ori["w"], *ori["xyz"]], np.float32),
                       "score": float(g.get("confidence", 0.0))})
    grasps.sort(key=lambda x: x["score"], reverse=True)
    if not grasps:
        raise RuntimeError("grasp_generation_failed: YAML contains zero grasps")
    return grasps, elapsed


def make_ik(env):
    cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
    return DifferentialIKController(cfg, num_envs=env.num_envs, device=env.device)


def step_pose(env, robot, controller, target, opened, steps, writers):
    root_pos = robot.data.root_state_w[:, :3]
    root_quat = robot.data.root_state_w[:, 3:7]
    target_pos = torch.tensor(target[:3, 3], device=env.device).float().repeat(env.num_envs, 1)
    target_quat = torch.tensor(Rotation.from_matrix(target[:3, :3]).as_quat()[[3, 0, 1, 2]], device=env.device).float().repeat(env.num_envs, 1)
    pos_b, quat_b = subtract_frame_transforms(root_pos, root_quat, target_pos, target_quat)
    controller.set_command(torch.cat([pos_b, quat_b], dim=-1))
    for _ in range(steps):
        ee_pos = robot.data.body_state_w[:, 0, :3]
        ee_quat = robot.data.body_state_w[:, 0, 3:7]
        jac = robot.root_physx_view.get_jacobians()[:, 0, :, :7]
        q_des = controller.compute(ee_pos, ee_quat, jac, robot.data.joint_pos[:, :7])
        # RoboLab's Franka gripper action uses 0.785... for open and 0.0 for
        # closed (the opposite of the boolean naming used by some examples).
        grip = torch.full((env.num_envs, 1), 0.785398163 if opened else 0.0, device=env.device)
        obs, reward, term, trunc, info = env.step(torch.cat([q_des, grip], dim=-1))
        for writer in writers:
            frame = unpack_image_obs(obs, env_id=0).get("combined_image")
            if frame is not None:
                writer.write(frame)
        if bool(term[0]) or bool(trunc[0]):
            break
    return obs, reward, term, trunc, info


def execute(env, robot, controller, grasp_world, writers):
    approach = grasp_world[:3, 2]
    pre = grasp_world.copy(); pre[:3, 3] -= approach * args_cli.approach_dist
    lift = grasp_world.copy(); lift[:3, 3] += np.array([0, 0, args_cli.lift_height], np.float32)
    result = None
    for pose, opened in ((pre, True), (grasp_world, False), (lift, False)):
        result = step_pose(env, robot, controller, pose, opened, args_cli.steps_per_phase, writers)
        if bool(result[2][0]) or bool(result[3][0]):
            break
    return result


def main():
    out = Path(args_cli.output_dir or (Path(PACKAGE_DIR) / "output" / "graspgenx_single_task" / args_cli.task))
    out.mkdir(parents=True, exist_ok=True); set_output_dir(str(out))
    mesh = Path("/tmp/task_object_mesh.obj"); grasp_yaml = Path("/tmp/grasps.yml")
    env, env_cfg = create_env(args_cli.task, device=args_cli.device, num_envs=1, use_fabric=True)
    try:
        import omni.usd
        name, prim_path, object_pose, obj = find_object(env)
        verts, faces = export_mesh(omni.usd.get_context().get_stage(), prim_path, mesh)
        grasps, gen_time = generate_grasps(mesh, grasp_yaml)
        grasps = grasps[:args_cli.top_k]
        robot, controller = env.scene["robot"], make_ik(env)
        results = []
        for rank, grasp in enumerate(grasps, 1):
            env.reset(); controller.reset()
            name2, _, pose2, _ = find_object(env)
            local = np.eye(4, dtype=np.float32)
            local[:3, :3] = Rotation.from_quat(grasp["quat"][[1, 2, 3, 0]]).as_matrix()
            local[:3, 3] = grasp["position"]
            writers = []
            if args_cli.save_video:
                writers = [VideoWriter(str(out / f"grasp_{rank:02d}.mp4"), fps=15)]
            started = time.perf_counter()
            try:
                result = execute(env, robot, controller, pose2 @ local, writers)
                success = result[4].get("success", False)
                if isinstance(success, torch.Tensor): success = bool(success[0].item())
                failure = None if success else "task_failed"
            except Exception as exc:
                success, failure = False, "ik_failed"
                print(f"grasp {rank} failed: {exc}")
            finally:
                for writer in writers: writer.release()
            results.append({"rank": rank, "score": grasp["score"], "success": bool(success),
                            "failure_reason": failure, "execution_time_s": time.perf_counter()-started})
        payload = {"task": args_cli.task, "object_name": name, "object_prim_path": prim_path,
                   "mesh_vertices": verts, "mesh_faces": faces, "top_k": len(grasps),
                   "num_attempts": len(results), "success_rate": sum(x["success"] for x in results)/len(results),
                   "grasp_generation_time_s": gen_time, "grasps": results}
        with open(out / f"{args_cli.task}.yml", "w") as f: yaml.safe_dump(payload, f, sort_keys=False)
        print(f"Task: {args_cli.task}\nObject: {name}\nTop-k: {len(results)}\nSuccess rate: {payload['success_rate']:.1%}\nAvg grasp generation time: {gen_time:.3f}s")
    finally:
        end_episode(env); env.close()


if __name__ == "__main__":
    try: main()
    except Exception as exc:
        print(f"FATAL: {exc}"); traceback.print_exc(); simulation_app.close(); sys.exit(1)
    simulation_app.close()
