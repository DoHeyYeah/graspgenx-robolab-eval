#!/usr/bin/env python3
"""Generate, rank, execute, and record GraspGenX grasps in RoboLab."""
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
parser.add_argument("--place-clearance", type=float, default=0.10)
parser.add_argument("--release-height", type=float, default=0.06)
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

from robolab.constants import PACKAGE_DIR, set_output_dir
from robolab.core.environments.runtime import create_env, end_episode
from robolab.core.observations.observation_utils import unpack_image_obs
from robolab.core.task.conditionals import object_in_container
from robolab.core.utils.video_utils import VideoWriter
from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs
from robolab.robots.droid import EEF_OFFSET_ROT

auto_register_droid_abs_ik_envs(task=args_cli.task)

EEF_TO_BASE_ROT = Rotation.from_quat(
    np.asarray(EEF_OFFSET_ROT, dtype=np.float32)[[1, 2, 3, 0]]
).as_matrix().T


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
    repo_root = Path(__file__).resolve().parents[1]
    graspgenx_dir = Path(os.environ.get("GRASPGENX_DIR", repo_root / "GraspGenX"))
    graspgenx_python = os.environ.get(
        "GRASPGENX_PYTHON", "/share/maochuan/conda_envs/graspgenx/bin/python"
    )
    cmd = [graspgenx_python, "scripts/demo_object_mesh.py",
           "--mesh_file", str(mesh_path), "--mesh_scale", "1.0",
           "--gripper_name", "robotiq_2f_85", "--grasp_threshold", "-1.0",
           "--return_topk", "--topk_num_grasps", "100", "--no-visualization",
           "--output_file", str(yaml_path)]
    graspgenx_env = os.environ.copy()
    graspgenx_env.pop("PYTHONPATH", None)
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=graspgenx_dir, text=True, env=graspgenx_env,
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


def step_pose(env, target, opened, steps, writers):
    target_pos = torch.tensor(target[:3, 3], device=env.device).float().repeat(env.num_envs, 1)
    # GraspGenX expresses poses in its +Z-approach/+X-closing control frame,
    # which matches RoboLab's eef_frame. DroidIKActionCfg controls base_link,
    # so use the same command-side conversion as RoboLab's run_abs_ik_demo.py:
    # target_base_quat = target_eef_quat * inverse(EEF_OFFSET_ROT).
    target_base_rot = target[:3, :3] @ EEF_TO_BASE_ROT
    target_quat = torch.tensor(
        Rotation.from_matrix(target_base_rot).as_quat()[[3, 0, 1, 2]], device=env.device
    ).float().repeat(env.num_envs, 1)
    grip = torch.full((env.num_envs, 1), 0.0 if opened else 1.0, device=env.device)
    action = torch.cat([target_pos, target_quat, grip], dim=-1)
    for _ in range(steps):
        obs, reward, term, trunc, info = env.step(action)
        for writer in writers:
            frame = unpack_image_obs(obs, env_id=0).get("combined_image")
            if frame is not None:
                writer.write(frame)
        if bool(term[0]) or bool(trunc[0]):
            break
    return obs, reward, term, trunc, info


def execute(env, grasp_world, bowl_world, writers):
    approach = grasp_world[:3, 2]
    pre = grasp_world.copy(); pre[:3, 3] -= approach * args_cli.approach_dist
    lift = grasp_world.copy(); lift[:3, 3] += np.array([0, 0, args_cli.lift_height], np.float32)
    result = None
    phase_trace = []
    pick_phases = (
        ("pregrasp", pre, True),
        ("reach", grasp_world, True),
        ("close", grasp_world, False),
        ("lift", lift, False),
    )
    for phase, pose, opened in pick_phases:
        result = step_pose(env, pose, opened, args_cli.steps_per_phase, writers)
        banana_pos = env.scene["banana"].data.root_pos_w[0].detach().cpu().numpy()
        phase_trace.append({"phase": phase, "banana_position": banana_pos.tolist()})
        if bool(result[2][0]) or bool(result[3][0]):
            return result, pose, phase_trace

    banana_lift_pos = env.scene["banana"].data.root_pos_w[0].detach().cpu().numpy()
    above_bowl = lift.copy()
    above_bowl[:2, 3] += bowl_world[:2, 3] - banana_lift_pos[:2]
    desired_drop_z = bowl_world[2, 3] + args_cli.release_height + args_cli.place_clearance
    above_bowl[2, 3] += desired_drop_z - banana_lift_pos[2]
    for phase, opened in (("transfer", False), ("release", True)):
        result = step_pose(env, above_bowl, opened, args_cli.steps_per_phase, writers)
        banana_pos = env.scene["banana"].data.root_pos_w[0].detach().cpu().numpy()
        phase_trace.append({"phase": phase, "banana_position": banana_pos.tolist()})
        if bool(result[2][0]) or bool(result[3][0]):
            break
    return result, above_bowl, phase_trace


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
        feasible_grasps = []
        for grasp in grasps:
            candidate_local = np.eye(4, dtype=np.float32)
            candidate_local[:3, :3] = Rotation.from_quat(grasp["quat"][[1, 2, 3, 0]]).as_matrix()
            candidate_local[:3, 3] = grasp["position"]
            candidate_world = object_pose @ candidate_local
            base_above_object = candidate_world[2, 3] > object_pose[2, 3] + 0.03
            downward_approach = candidate_world[2, 2] < -0.5
            if base_above_object and downward_approach:
                xy_offset = float(np.linalg.norm(grasp["position"][:2]))
                fingertip_height_error = abs(float(grasp["position"][2]) - 0.136)
                closing_axis_error = 1.0 - abs(float(candidate_local[0, 0]))
                geometry_cost = xy_offset / 0.05 + fingertip_height_error / 0.03 + closing_axis_error
                feasible_grasps.append((geometry_cost, grasp))
        feasible_grasps.sort(key=lambda item: item[0])
        print(f"Scene-feasible top-down grasps: {len(feasible_grasps)}/{len(grasps)}")
        grasps = ([grasp for _, grasp in feasible_grasps] or grasps)[:args_cli.top_k]
        robot = env.scene["robot"]
        results = []
        for rank, grasp in enumerate(grasps, 1):
            # Keep the first attempt in exactly the state used to transform and
            # rank the generated grasps. Subsequent attempts require a reset.
            if rank > 1:
                env.reset()
            _, _, pose2, _ = find_object(env)
            bowl_obj = env.scene["bowl"]
            bowl_pose = mat_from_pose(
                bowl_obj.data.root_pos_w[0].detach().cpu().numpy(),
                bowl_obj.data.root_quat_w[0].detach().cpu().numpy(),
            )
            initial_object_z = float(pose2[2, 3])
            local = np.eye(4, dtype=np.float32)
            local[:3, :3] = Rotation.from_quat(grasp["quat"][[1, 2, 3, 0]]).as_matrix()
            local[:3, 3] = grasp["position"]
            writers = []
            if args_cli.save_video:
                writers = [VideoWriter(str(out / f"grasp_{rank:02d}.mp4"), fps=15)]
            grasp_world = pose2 @ local
            started = time.perf_counter()
            phase_trace = []
            try:
                result, final_target, phase_trace = execute(env, grasp_world, bowl_pose, writers)
                task_success = object_in_container(
                    env, object="banana", container="bowl", gripper_name="gripper",
                    tolerance=0.0, require_contact_with=True,
                    require_gripper_detached=True, env_id=0,
                )
                if isinstance(task_success, torch.Tensor): task_success = bool(task_success[0].item())
                _, _, final_object_pose, _ = find_object(env)
                lift_delta = float(final_object_pose[2, 3]) - initial_object_z
                body_ids, _ = robot.find_bodies("base_link")
                actual_ee_pos = robot.data.body_state_w[0, body_ids[0], :3].detach().cpu().numpy()
                ee_position_error = float(np.linalg.norm(actual_ee_pos - final_target[:3, 3]))
                finger_ids, _ = robot.find_joints("finger_joint")
                finger_joint_position = float(robot.data.joint_pos[0, finger_ids[0]].item())
                success = bool(task_success)
                failure = None if success else "banana_not_placed_in_bowl"
            except Exception as exc:
                success, task_success, lift_delta, failure = False, False, 0.0, "ik_failed"
                ee_position_error, finger_joint_position = float("nan"), float("nan")
                print(f"grasp {rank} failed: {exc}")
            finally:
                for writer in writers: writer.release()
            results.append({"rank": rank, "score": grasp["score"], "success": bool(success),
                            "task_success": bool(task_success), "lift_delta_m": lift_delta,
                            "ee_position_error_m": ee_position_error,
                            "finger_joint_position_rad": finger_joint_position,
                            "grasp_local_position": [float(x) for x in grasp["position"]],
                            "grasp_world_position": [float(x) for x in grasp_world[:3, 3]],
                            "phase_trace": phase_trace,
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
