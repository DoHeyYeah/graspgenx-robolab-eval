# GraspGenX RoboLab Evaluation

Rule-based GraspGenX pick-and-place evaluation in RoboLab simulation benchmarks.

## Scope

- Mesh-based grasp generation with GraspGenX
- USD object mesh extraction from IsaacSim/RoboLab scenes
- Local-object to world-frame grasp transformation
- RoboLab absolute-IK execution with GraspGenX-to-DROID frame conversion
- Scene-aware grasp filtering and dynamic bowl-center placement correction
- Native RoboLab task-success evaluation, YAML phase traces, and MP4 recording

The validated target is `BananaInBowlTask`. cuRobo is not required.

## Main script

With RoboLab at `/share/maochuan/code/RoboLab`, GraspGenX cloned into this
repository as `GraspGenX/`, and its environment at
`/share/maochuan/conda_envs/graspgenx`:

```bash
source /share/maochuan/use_my_conda.sh
export PYTHONPATH=/share/maochuan/code/RoboLab:/share/maochuan/code/RoboLab/.venv/lib/python3.11/site-packages
export OMNI_KIT_ACCEPT_EULA=Y
/share/maochuan/conda_envs/robocasa/bin/python scripts/evaluate_single_task.py \
  --task BananaInBowlTask \
  --top-k 1 \
  --steps-per-phase 60 \
  --output-dir output/banana_pick_place \
  --device cuda:0 \
  --headless
```

The script exports the target mesh, runs local GraspGenX with the Robotiq 2F-85
descriptor, filters scene-feasible grasps, executes pick-and-place through
RoboLab's absolute-IK action interface, and writes YAML and MP4 results under
`output/`.

## Included scripts

- `scripts/evaluate_single_task.py`: validated end-to-end pick-and-place evaluator.
- `scripts/graspgenx_robolab_grasp_ik.py`: reference Differential IK grasp runner.
- `scripts/graspgenx_robolab_grasp.py`: earlier RoboLab grasp execution prototype.

## Notes

This repository contains evaluation code only. RoboLab, IsaacSim, GraspGenX model
weights, datasets, ROS bags, and generated videos are intentionally excluded.
Results depend on the installed versions and the local simulation assets.


## HumanSyn: calibrated human-video MANO actions

[`humansyn`](humansyn/README.md) provides calibrated MANO anchoring, Wan2.2 video generation, VDA metric calibration, improved HaWoR, and depth-based MANO lift from RGB-D, camera calibration, table height, and a 3-D light position.

```bash
python3 -m humansyn.setup_checkpoints
/share/maochuan/conda_envs/robocasa/bin/python -m pytest humansyn/tests -q
```

See [`humansyn/README.md`](humansyn/README.md) for the full CLI, coordinates, outputs, environments, staged resume controls, and verification details.

## 人类的动作到机器人的动作，从而完成任务：


/share/maochuan/code/graspgenx-robolab-eval/planning_policy