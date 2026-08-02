#!/usr/bin/env python3
"""Collect successful RoboLab trajectories with classification-routed controls."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from isaaclab.app import AppLauncher


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    # Direct execution puts the package directory, not its parent, on sys.path.
    sys.path.insert(0, str(REPO_ROOT))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True, help="One of the 120 classified task names")
parser.add_argument("--plan-file", type=Path, required=True, help="JSON attempt plans")
parser.add_argument(
    "--classification",
    type=Path,
    default=REPO_ROOT / "task_classification" / "classification_manifest.json",
)
parser.add_argument("--num-successes", type=int, default=1)
parser.add_argument("--max-attempts", type=int, default=20)
parser.add_argument("--seed-base", type=int, default=0)
parser.add_argument("--cycle-plans", action="store_true")
parser.add_argument("--output-dir", type=Path, default=None)
parser.add_argument(
    "--overwrite",
    action="store_true",
    help="Delete an existing collector output directory before starting",
)
parser.add_argument(
    "--record-images",
    action="store_true",
    help="Include flattened policy observations/images in HDF5 (large)",
)
parser.add_argument("--enable-subtask", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


def default_output_dir(task: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return REPO_ROOT / "output" / "successful_trajectories" / task / stamp


def prepare_output_dir(path: Path, overwrite: bool) -> None:
    path = path.resolve()
    protected = {Path("/").resolve(), Path.home().resolve(), REPO_ROOT.resolve()}
    if path in protected:
        raise ValueError(f"Refusing to use protected directory as output: {path}")
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Output directory is not empty: {path}. Choose another path or pass --overwrite."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def main() -> int:
    from isaaclab.managers import DatasetExportMode

    import robolab.constants
    from robolab.core.environments.runtime import create_env, end_episode
    from robolab.registrations.droid.auto_env_registrations_abs_ik import (
        auto_register_droid_abs_ik_envs,
    )
    from robolab.robots.droid import EEF_OFFSET_ROT

    from planning_policy.classification import TaskClassificationIndex
    from planning_policy.collector import CollectionConfig, SuccessfulTrajectoryCollector
    from planning_policy.factory import create_policy
    from planning_policy.plans import JsonPlanRepository

    index = TaskClassificationIndex.load(args_cli.classification)
    task = index.get(args_cli.task)
    output_dir = (args_cli.output_dir or default_output_dir(task.task_name)).resolve()
    prepare_output_dir(output_dir, args_cli.overwrite)

    robolab.constants.RECORD_IMAGE_DATA = bool(args_cli.record_images)
    robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = bool(args_cli.enable_subtask)
    robolab.constants.set_output_dir(str(output_dir))

    auto_register_droid_abs_ik_envs(task=task.task_name)
    env, env_cfg = create_env(
        task.task_name,
        device=args_cli.device,
        num_envs=1,
        use_fabric=True,
        policy=f"planning_policy/{task.category}",
    )
    provider = JsonPlanRepository(
        args_cli.plan_file, cycle_attempts=args_cli.cycle_plans
    )
    policy = create_policy(
        task.category,
        provider,
        eef_offset_wxyz=EEF_OFFSET_ROT,
    )
    try:
        # Must be set before the collector opens its HDF5 handler.
        env.recorder_manager.cfg.dataset_export_mode = (
            DatasetExportMode.EXPORT_SUCCEEDED_ONLY
        )
        collector = SuccessfulTrajectoryCollector(
            env=env,
            env_cfg=env_cfg,
            policy=policy,
            task=task,
            output_dir=output_dir,
            config=CollectionConfig(
                num_successes=args_cli.num_successes,
                max_attempts=args_cli.max_attempts,
                seed_base=args_cli.seed_base,
            ),
        )
        summary = collector.collect()
        print(json.dumps({
            "task": summary.task_name,
            "category": summary.category,
            "complete": summary.complete,
            "successes": summary.collected_successes,
            "attempts": summary.attempts_used,
            "output_hdf5": summary.output_hdf5,
        }, ensure_ascii=False, indent=2))
        return 0 if summary.complete else 2
    finally:
        policy.close()
        end_episode(env)
        env.close()


if __name__ == "__main__":
    exit_code = 1
    try:
        exit_code = main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        traceback.print_exc()
    finally:
        simulation_app.close()
    raise SystemExit(exit_code)
