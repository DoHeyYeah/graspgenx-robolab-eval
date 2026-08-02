# GraspGenX RoboLab Evaluation

本仓库面向 RoboLab 120-task benchmark，覆盖任务分析、数据集划分、规划策略路由、成功轨迹采集，以及人类视频 MANO 动作生成；同时保留一个已在 `BananaInBowlTask` 上验证的 GraspGenX 单任务抓取基线。

## 仓库能力概览

| 模块 | 作用 | 当前状态 |
|---|---|---|
| `scripts/` | 导出 RoboLab 物体网格、调用 GraspGenX、执行 absolute-IK PnP | `BananaInBowlTask` 已验证 |
| `task_classification/` | 将 120 个任务分为 `PnP`、`PnP_long_terms`、`human_skill` | 120 项完整覆盖 |
| `eval_classification/` | 按类别、难度和场景划分 train 80 / test 40 | train/test 场景互斥 |
| `planning_policy/` | 三类任务的统一控制接口和成功轨迹采集 | dependency-light 测试通过 |
| `humansyn/` | RGB-D 首帧到校准后的 MANO action | anchor、VDA、HaWoR、lift 已实测 |

## 整体框架

```text
RoboLab task source + task_metadata.json
                  │
                  ▼
        task_classification/
       ┌──────────┼──────────────┐
       ▼          ▼              ▼
      PnP   PnP_long_terms   human_skill
       │          │              │
       └──────────┴──────┬───────┘
                         ▼
              eval_classification/
                train 80 / test 40
                         │
                         ▼
                planning_policy/
      PlanProvider → policy router → (T, 8) actions
                         │
                         ▼
             RoboLab absolute-IK environment
                         │
                         ▼
       successful_trajectories.hdf5 + manifest

human_skill auxiliary path:
RGB-D + camera + table + light
        → humansyn → calibrated MANO action
        → MANO-to-robot retarget
        → HumanSkillPolicy (T, 8)
```

`humansyn` 输出相机坐标中的 MANO 参数和校准后的手部几何，不是可直接发送给 RoboLab 的机器人动作。`HumanSkillPolicy` 要求输入已经 retarget 成 RoboLab `base_link` absolute-IK 的 `(T, 8)` action。

## 目录结构

```text
graspgenx-robolab-eval/
├── scripts/                    # GraspGenX–RoboLab 单任务基线
├── task_classification/        # 120-task 三类规划能力划分
│   ├── PnP/
│   ├── PnP_long_terms/
│   └── human_skill/
├── eval_classification/        # train/test 场景互斥划分
│   ├── train/
│   └── test/
├── planning_policy/            # 策略、plan schema、collector
├── humansyn/                   # 人手视频与 MANO 生成链路
│   ├── anchor/
│   ├── depth/
│   ├── video_gen/
│   ├── hawor_backend/
│   ├── vendor/
│   ├── examples/
│   └── tests/
├── tests/                      # planning_policy 单元测试
├── GraspGenX/                  # 本地外部 clone；git ignored
├── thirdpairty/checkpoints/    # 模型软链接；git ignored
└── output/                     # 运行输出；git ignored
```

## 已完成的主要修改

### 1. GraspGenX–RoboLab PnP 基线

[`scripts/evaluate_single_task.py`](scripts/evaluate_single_task.py) 实现：

- 从 Isaac USD stage 提取目标物体 mesh，并转换回物体局部坐标；
- 调用本地 GraspGenX，以 Robotiq 2F-85 生成候选抓取；
- 将抓取从 object-local frame 转换到 world frame；
- 根据 top-down approach 和场景几何过滤、排序候选；
- 通过 RoboLab absolute-IK 执行 `pregrasp → reach → close → lift → transfer → release`；
- 使用 RoboLab 原生任务条件判断成功，输出 YAML phase trace 和 MP4。

该脚本目前仍包含 `banana`、`bowl` 和单次 top-down transfer 的任务特定逻辑。`PnP` 分类表示任务原则上可由参数化 PnP primitive 完成，不表示该脚本已经能无修改运行全部 PnP 任务。

### 2. 120-task 规划能力分类

[`task_classification/`](task_classification/README.md) 以任务源码的 success/termination predicate 为最终依据，而不是只根据自然语言或 `num_subtasks`：

| Category | Count | 定义 |
|---|---:|---|
| `PnP` | 61 | 单物体、一次抓取-转移-释放或抓取-抬起 |
| `PnP_long_terms` | 55 | 多物体或多阶段，需要重复 PnP 并维护顺序/状态 |
| `human_skill` | 4 | 显式要求 upright 等纯 PnP 无法满足的姿态技能 |

产物包括 `classification_manifest.json`、`all_tasks.csv`、三个类别目录的 `tasks.json/tasks.txt`，以及不依赖 Isaac Sim 的生成脚本。

```bash
python3 task_classification/classify_tasks.py \
  --metadata /share/maochuan/code/RoboLab/robolab/tasks/_metadata/task_metadata.json
```

### 3. Train 80 / Test 40 划分

[`eval_classification/`](eval_classification/README.md) 联合考虑规划类别与 RoboLab 难度，并将共享同一 `.usda` 场景的任务放在同一侧，避免场景布局泄漏。

| Split | Tasks | Scenes | Simple | Moderate | Complex |
|---|---:|---:|---:|---:|---:|
| train | 80 | 33 | 43 | 26 | 11 |
| test | 40 | 14 | 21 | 13 | 6 |

```bash
python3 eval_classification/split_tasks.py
```

脚本检查 120 项完整覆盖、80/40 数量、无重复、场景互斥、联合分层数量，以及两侧均覆盖三种规划类别和三档难度。

### 4. 三类规划策略与成功轨迹采集

[`planning_policy/`](planning_policy/README.md) 将计划生成、动作执行、成功判定和数据保存分离：

| Category | Controller | Plan |
|---|---|---|
| `PnP` | `PnPPolicy` | 一个 absolute-IK PnP primitive |
| `PnP_long_terms` | `PnPLongTermsPolicy` | 两个或更多有序 PnP primitives |
| `human_skill` | `HumanSkillPolicy` | retarget 后的 RoboLab `(T, 8)` actions |

三者由 `create_policy()` 根据分类自动路由，统一动作格式为：

```text
[x, y, z, qw, qx, qy, qz, gripper]
```

PnP waypoint 表示 world-frame `eef_frame` pose；执行前使用 RoboLab `EEF_OFFSET_ROT` 转成 `DroidIKActionCfg` 控制的 `base_link` pose。

```bash
export PYTHONPATH=/share/maochuan/code/RoboLab:$PYTHONPATH
python3 planning_policy/collect_success.py \
  --task BananaInBowlTask \
  --plan-file /path/to/generated_plans.json \
  --num-successes 10 \
  --max-attempts 50 \
  --device cuda:0 \
  --headless
```

Collector 使用 RoboLab termination signal 和 `EXPORT_SUCCEEDED_ONLY`，失败时清空 recorder buffer，输出：

- `successful_trajectories.hdf5`；
- `collection_manifest.json`，记录 seed、阶段、termination step 和失败原因。

计划格式见 [`planning_policy/plan_schema.example.json`](planning_policy/plan_schema.example.json)。真实规划器只需实现 `PlanProvider`，即可替换 GraspGenX planner、长程 decomposer 或 human-action retargeter。

### 5. HumanSyn：RGB-D 到校准 MANO action

[`humansyn/`](humansyn/README.md) 从 EgoS2/HumanSyn 复制并改造所需实现，运行时不 import 原目录：

1. 同步缩放 RGB、初始 metric depth 和 OpenCV intrinsics；
2. 根据相机外参和世界坐标桌面高度放置 MANO+forearm；
3. 用三维世界光源生成阴影，通过 z-buffer 处理遮挡并更新首帧 depth；
4. 使用 copied DiffSynth 调用 Wan2.2 I2V；
5. 使用 copied Video Depth Anything 估计 temporal relative depth；
6. 以首帧 metric depth 拟合 `1/z = a*d + b`；
7. 使用 copied improved HaWoR 估计左右手 MANO；
8. 从校准 depth 采样 wrist surface，将 MANO translation、joints 和 vertices lift 到 metric 空间。

模型不进入 git。先创建软链接：

```bash
python3 -m humansyn.setup_checkpoints
```

完整入口：

```bash
/share/maochuan/conda_envs/hawor/bin/python -m humansyn.pipeline \
  --image /path/frame0.png \
  --depth /path/depth0.npy \
  --intrinsics /path/intrinsics.npy \
  --extrinsics /path/camera_to_world.npy \
  --extrinsics-convention camera-to-world \
  --table-height 0.72 \
  --light-position 0.3 -0.2 1.8 \
  --instruction "put the red block into the bowl" \
  --output-dir output/humansyn/example \
  --video-python /path/to/wan/python \
  --vda-python /share/maochuan/conda_envs/video_depth_anything/bin/python \
  --hawor-python /share/maochuan/conda_envs/hawor/bin/python \
  --resume
```

最终输出：

- `generated.mp4`；
- `camera_intrinsics.npy`；
- `depth.npy`：`(T, H, W)`，单位 metre，表示 camera-z；
- `human_action.npz`：保留原左右手 `trans/rot/hand_pose/betas/pose/theta/beta/valid/frame_valid` schema；
- `pipeline_manifest.json`。

## 外部环境与本地路径

仓库不会提交 RoboLab/Isaac Sim、GraspGenX 权重、Wan/VDA/HaWoR/MANO checkpoint、数据集、HDF5、视频和运行输出。

```text
RoboLab:      /share/maochuan/code/RoboLab
GraspGenX:    ./GraspGenX
GraspGenX py: /share/maochuan/conda_envs/graspgenx/bin/python
HaWoR py:     /share/maochuan/conda_envs/hawor/bin/python
VDA py:       /share/maochuan/conda_envs/video_depth_anything/bin/python
checkpoints:  ./thirdpairty/checkpoints
```

运行 RoboLab 前：

```bash
source /share/maochuan/use_my_conda.sh
export PYTHONPATH=/share/maochuan/code/RoboLab:/share/maochuan/code/RoboLab/.venv/lib/python3.11/site-packages
export OMNI_KIT_ACCEPT_EULA=Y
```

## 快速验证

不需要 Isaac Sim：

```bash
/share/maochuan/conda_envs/robocasa/bin/python -m pytest tests/test_planning_policy.py -q
/share/maochuan/conda_envs/robocasa/bin/python -m pytest humansyn/tests -q
python3 eval_classification/split_tasks.py
```

HumanSyn 已完成 CPU suite 4/4，以及真实 MANO anchor、VDA、inverse-depth calibration、improved HaWoR 和 metric lift；测试片段为 9/9 有效 lift。Wan2.2 prompt、配置、checkpoint 和 copied DiffSynth import 已 dry-run 验证，14B 视频模型未作为常规测试完整加载。

RoboLab Banana-in-Bowl 基线：

```bash
/share/maochuan/conda_envs/robocasa/bin/python scripts/evaluate_single_task.py \
  --task BananaInBowlTask \
  --top-k 1 \
  --steps-per-phase 60 \
  --output-dir output/banana_pick_place \
  --device cuda:0 \
  --headless
```

## 当前边界

- GraspGenX 单任务脚本还不是 61 个 PnP 任务的通用语义解析器。
- Planning policy 当前主要完成 dependency-light 接口验证；真实 IK、接触行为和 120-task 成功率仍需在可运行 Isaac Sim 的机器上评估。
- `PnP_long_terms` 已有有序 primitive 执行接口，但高层 task decomposition 由实际 `PlanProvider` 提供。
- HumanSyn 输出 MANO action；MANO-to-DROID retarget 是进入 `HumanSkillPolicy` 前的独立步骤。
- 本机没有 Wan2.2-Lightning LoRA，默认配置使用 base Wan2.2 40 steps。

## 子模块文档

- [任务分类](task_classification/README.md)
- [Train/test 划分](eval_classification/README.md)
- [规划策略与成功轨迹采集](planning_policy/README.md)
- [HumanSyn](humansyn/README.md)
