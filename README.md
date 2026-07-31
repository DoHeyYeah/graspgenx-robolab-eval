# GraspGenX RoboLab Evaluation

Rule-based evaluation of GraspGenX grasp generation in RoboLab simulation benchmarks.
The project focuses on a transparent, video-optional evaluation pipeline rather than
policy training.

## Scope

- Mesh-based grasp generation with GraspGenX
- USD object mesh extraction from IsaacSim/RoboLab scenes
- Local-object to world-frame grasp transformation
- Differential IK execution with pre-grasp, grasp, and lift phases
- RoboLab task success evaluation and per-grasp YAML reports

The initial target is `BananaInBowlTask`. cuRobo is intentionally not required in
the baseline so that grasp quality, frame conventions, and execution failures can
be inspected independently.

## Main script

On a RoboLab environment with GraspGenX available:

```bash
cd ~/RoboLab
source .venv/bin/activate
PYOPENGL_PLATFORM=egl python scripts/evaluate_single_task.py \
  --task BananaInBowlTask \
  --top-k 5 \
  --save-video
```

The script exports the selected object's mesh, calls GraspGenX through
`uv run --no-sync`, executes the top-ranked grasps with IsaacLab's
`DifferentialIKController`, and writes a YAML summary under `output/`.

## Included scripts

- `scripts/evaluate_single_task.py`: first video-first single-task evaluator.
- `scripts/graspgenx_robolab_grasp_ik.py`: reference Differential IK grasp runner.
- `scripts/graspgenx_robolab_grasp.py`: earlier RoboLab grasp execution prototype.

## Notes

This repository contains evaluation code only. RoboLab, IsaacSim, GraspGenX model
weights, datasets, ROS bags, and generated videos are intentionally excluded.
Results depend on the installed versions and the local simulation assets.
