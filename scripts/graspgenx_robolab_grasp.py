#!/usr/bin/env python3
"""
graspgenx_robolab_grasp.py
GraspGen-X → RoboLab 数据流验证脚本

产出:
- 终端: 物体位姿、抓取位姿、执行结果、成功率
- YAML: output/graspgenx_grasp/results.yml
- 视频: output/graspgenx_grasp/grasp_attempt.mp4 (如 --video-mode all)

Usage:
    python scripts/graspgenx_robolab_grasp.py \
        --yaml /tmp/banana_grasps.yml \
        --task BananaInBowlTask \
        --top-k 1 \
        --headless
"""

import argparse
import os
import sys
import traceback
import yaml
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Execute GraspGen-X grasps in RoboLab")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments")
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--yaml", type=str, required=True, help="GraspGen-X YAML output path")
parser.add_argument("--task", type=str, default="BananaInBowlTask", help="RoboLab task name")
parser.add_argument("--top-k", type=int, default=3, help="Try top-K grasps")
parser.add_argument("--approach-dist", type=float, default=0.08, help="Pre-grasp approach distance (m)")
parser.add_argument("--lift-height", type=float, default=0.15, help="Lift height after grasp (m)")
parser.add_argument("--steps-per-phase", type=int, default=20, help="Steps per motion phase")
parser.add_argument("--video-mode", type=str, default="none", choices=["all", "viewport", "sensor", "none"])

args_cli, _ = parser.parse_known_args()
args_cli.enable_cameras = True
args_cli.save_videos = args_cli.video_mode != "none"
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from robolab.constants import PACKAGE_DIR, set_output_dir
from robolab.core.environments.runtime import create_env, end_episode
from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs
from robolab.core.observations.observation_utils import unpack_image_obs, unpack_viewport_cams
from robolab.core.utils.video_utils import VideoWriter

auto_register_droid_envs()


def parse_grasp_yaml(yaml_path: str):
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    grasps = []
    for grasp_id, g in data.get('grasps', {}).items():
        pos = np.array(g['position'], dtype=np.float32)
        w = g['orientation']['w']
        xyz = g['orientation']['xyz']
        quat = np.array([w, xyz[0], xyz[1], xyz[2]], dtype=np.float32)
        score = float(g['confidence'])
        grasps.append({'position': pos, 'quat': quat, 'score': score})
    grasps.sort(key=lambda x: x['score'], reverse=True)
    print(f"Parsed {len(grasps)} grasps, score range: [{grasps[-1]['score']:.3f}, {grasps[0]['score']:.3f}]")
    return grasps


def quat_to_se3(position, quat_wxyz):
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix()
    T[:3, 3] = position
    return T


def get_object_world_pose(env, object_name="banana"):
    possible_names = [object_name, object_name.replace("_", ""), 
                      f"{object_name}_object", "object", "target_object"]
    for name in possible_names:
        if name in env.scene.keys():
            obj = env.scene[name]
            pos = obj.data.root_pos_w[0].cpu().numpy()
            quat = obj.data.root_quat_w[0].cpu().numpy()
            T = np.eye(4, dtype=np.float32)
            T[:3, :3] = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
            T[:3, 3] = pos
            print(f"  Found object '{name}' at pos=[{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
            return T
    print("  Available scene objects:")
    for k in env.scene.keys():
        print(f"    - {k}")
    print("  WARNING: Object not found, using identity pose")
    return np.eye(4, dtype=np.float32)


def build_action(joint_positions, gripper_open, device):
    """构建 action，确保所有 tensor 在同一 device 上"""
    gripper_width = 0.0 if gripper_open else 0.785398163
    gripper_action = torch.tensor([gripper_width], dtype=torch.float32, device=device)
    action = torch.cat([joint_positions[:7], gripper_action]).unsqueeze(0)
    return action


def execute_grasp_trajectory(env, grasp_world_pose, approach_dist=0.08, lift_height=0.15, 
                              steps_per_phase=20, video_writers=None):
    robot = env.scene["robot"]
    T = grasp_world_pose
    approach_dir = T[:3, 2]

    pre_grasp = T.copy()
    pre_grasp[:3, 3] -= approach_dir * approach_dist
    grasp_pose = T.copy()
    lift_pose = T.copy()
    lift_pose[:3, 3] += np.array([0, 0, lift_height], dtype=np.float32)

    phases = [("pre-grasp", pre_grasp, True), ("grasp", grasp_pose, False), ("lift", lift_pose, False)]

    for phase_name, target_T, gripper_open in phases:
        print(f"  [{phase_name}] Executing {steps_per_phase} steps...")
        for step in range(steps_per_phase):
            current_joint_pos = robot.data.joint_pos[0, :7]
            action = build_action(current_joint_pos, gripper_open, env.device)
            obs, reward, terminated, truncated, info = env.step(action)

            if video_writers is not None:
                for vw in video_writers:
                    frame = unpack_image_obs(obs, env_id=0).get("combined_image")
                    if frame is not None:
                        vw.write(frame)

            if terminated[0] or truncated[0]:
                return obs, reward, terminated, truncated, info
    return obs, reward, terminated, truncated, info


def save_results_yaml(output_dir, results, task_name, object_pose):
    yaml_path = os.path.join(output_dir, "results.yml")
    data = {
        "task": task_name,
        "object_world_pose": object_pose.tolist(),
        "num_attempts": len(results),
        "success_rate": sum(r['success'] for r in results) / len(results) if results else 0,
        "attempts": [
            {
                "grasp_idx": r['grasp_idx'],
                "score": float(r['score']),
                "success": bool(r['success']),
            }
            for r in results
        ]
    }
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)
    print(f"Results saved to: {yaml_path}")


def main():
    output_dir = os.path.join(PACKAGE_DIR, "output", "graspgenx_grasp")
    os.makedirs(output_dir, exist_ok=True)
    set_output_dir(output_dir)

    grasps = parse_grasp_yaml(args_cli.yaml)
    top_k = min(args_cli.top_k, len(grasps))

    print(f"\nCreating environment: {args_cli.task}")
    env, env_cfg = create_env(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=True)

    object_world_pose = get_object_world_pose(env, object_name="banana")

    video_writers = []
    if args_cli.save_videos:
        video_path = os.path.join(output_dir, "grasp_attempt.mp4")
        video_writers.append(VideoWriter(video_path, fps=15))
        print(f"Saving video to: {video_path}")

    print(f"\nTask: {env_cfg.instruction}")
    print(f"Trying top-{top_k} grasps...")

    results = []
    for grasp_idx, grasp in enumerate(grasps[:top_k]):
        print(f"\n{'='*60}")
        print(f"Grasp {grasp_idx+1}/{top_k} (score={grasp['score']:.4f})")
        print(f"{'='*60}")

        grasp_local = quat_to_se3(grasp['position'], grasp['quat'])
        grasp_world = object_world_pose @ grasp_local

        print(f"Grasp local pos: [{grasp['position'][0]:.3f}, {grasp['position'][1]:.3f}, {grasp['position'][2]:.3f}]")
        print(f"Grasp world pos: [{grasp_world[0,3]:.3f}, {grasp_world[1,3]:.3f}, {grasp_world[2,3]:.3f}]")

        obs, info = env.reset()
        obs, reward, terminated, truncated, info = execute_grasp_trajectory(
            env, grasp_world, approach_dist=args_cli.approach_dist,
            lift_height=args_cli.lift_height, steps_per_phase=args_cli.steps_per_phase,
            video_writers=video_writers if args_cli.save_videos else None
        )

        success = info.get('success', False)
        if isinstance(success, torch.Tensor):
            success = success[0].item()
        results.append({'grasp_idx': grasp_idx, 'score': grasp['score'], 'success': bool(success)})
        print(f"Result: {'SUCCESS' if success else 'FAILED'}")

    for vw in video_writers:
        vw.release()

    save_results_yaml(output_dir, results, args_cli.task, object_world_pose)

    print(f"\n{'='*60}\nSummary\n{'='*60}")
    for r in results:
        print(f"  Grasp {r['grasp_idx']+1}: score={r['score']:.4f}, success={r['success']}")
    success_count = sum(r['success'] for r in results)
    success_rate = success_count / len(results) if results else 0
    print(f"\nSuccess rate: {success_rate*100:.1f}% ({success_count}/{len(results)})")

    end_episode(env)
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
