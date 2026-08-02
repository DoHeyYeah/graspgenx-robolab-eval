# Planning policy control interfaces

该包为 `task_classification` 中三类任务提供统一的成功轨迹采集接口。它把“生成计划”“执行控制”和“判定/保存成功轨迹”分开：

| Category | Controller | Plan input |
|---|---|---|
| `PnP` | `PnPPolicy` | 一个由 absolute-IK waypoints 构成的 PnP primitive |
| `PnP_long_terms` | `PnPLongTermsPolicy` | 两个或更多有序 PnP primitives |
| `human_skill` | `HumanSkillPolicy` | 人类视频经 retarget 后的 `(T, 8)` RoboLab absolute-IK actions |

`create_policy()` 根据 `classification_manifest.json` 的类别路由。三种 controller 都实现：

```python
policy.reset(context, env=env, env_cfg=env_cfg)
step = policy.act(observation)
# step.action: [x, y, z, qw, qx, qy, qz, gripper]
```

## 成功轨迹采集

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

采集器具有以下约束：

- 只支持 `num_envs=1`，保证候选计划、seed 和 HDF5 demo 一一对应。
- 使用 RoboLab 原生 termination signal 判定成功，不根据 waypoint 是否执行完毕猜测成功。
- recorder 强制使用 `EXPORT_SUCCEEDED_ONLY`。
- 自动关闭 streaming flush；成功未知时提前 flush 会让失败 episode 污染成功文件。
- 失败后显式清空 recorder buffer，并复用尚未消费的 demo index。
- 输出 `successful_trajectories.hdf5` 和 `collection_manifest.json`；后者记录每次尝试的 seed、阶段、termination step 和失败原因。
- 默认拒绝写入非空输出目录；只有显式传入 `--overwrite` 才会清空该目录。

## Plan provider

CLI 使用 `JsonPlanRepository`，格式见 `plan_schema.example.json`。示例中的坐标仅展示 schema，不能作为真实控制目标。

实际规划器应实现 `PlanProvider`：

```python
class MyProvider:
    def pnp_plan(self, context, *, env, env_cfg):
        # 可在 env reset 后读取物体位姿、调用 GraspGenX、生成候选抓取和放置 waypoint
        return PnPAttemptPlan(...)

    def human_plan(self, context, *, env, env_cfg):
        # 加载人类视频结果，完成相机/人手到机器人 absolute-IK 的 retarget
        return HumanAttemptPlan(...)
```

这样后续替换 GraspGenX planner、长程 task decomposer 或 human-video retargeter 时，不需要修改采集器。

## 坐标约定

PnP JSON 中 waypoint 表示 world-frame `eef_frame` pose。控制器使用 RoboLab 的 `EEF_OFFSET_ROT` 转换成 `DroidIKActionCfg` 实际控制的 `base_link` pose：

```text
q_base = q_eef * inverse(EEF_OFFSET_ROT)
```

human-skill action 文件必须已经是 RoboLab base-link absolute-IK 动作，形状严格为 `(T, 8)`。视频姿态不能未经 retarget 直接传给控制器。

## 当前验证范围

当前机器不支持 Isaac Sim，因此这里可以完成 dependency-light 单元测试、classification 路由、plan schema、动作维度、EEF quaternion 转换、长程 primitive 顺序和成功/失败 recorder 行为检查。真实接触、IK 收敛和每个任务的成功率仍需在可运行 Isaac Sim 的机器上验证。
