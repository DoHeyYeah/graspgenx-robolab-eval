# RoboLab 120-task planning classification

该目录把 RoboLab benchmark 的 120 个任务按规划能力分成互斥且完备的三类：

| Category | Count | Definition |
|---|---:|---|
| `PnP` | 61 | 一个被操作物体，一次抓取-转移-释放（或抓取-抬起） |
| `PnP_long_terms` | 55 | 多个物体或多个阶段，需要重复 PnP 并维护状态/顺序 |
| `human_skill` | 4 | 成功条件显式要求 upright 姿态，纯平移式 PnP 不足 |

## 判定口径

- 以任务源码中的 termination/success predicate 为最终标准，instruction 和 metadata 只作辅助。
- 不直接用 `num_subtasks` 判定动作次数；该字段会把“抓住”“抬起”“空间关系”等原子条件分别计数。
- 单物体相对放置（前/后/左/右）、放到平面、放入容器、把一个物体叠到另一个上，均属于一次 PnP。
- 多物体分拣、多个物体放入同一容器、搭塔/拆塔、带顺序的多次放置属于 `PnP_long_terms`。
- `object_upright` 成功条件属于 `human_skill`。`StackWhiteMugsTask` 是一个重要边界：源码只调用 `stacked`，没有调用 `object_upright`，所以按代码接口归 `PnP`。

## 与当前 pipeline 的关系

当前 `scripts/evaluate_single_task.py` 已验证的是 `BananaInBowlTask`，其实现仍硬编码了 `banana`、`bowl`、top-down grasp 和一次 transfer/release。这里的 `PnP` 表示可以通过**参数化同一动作原语**完成，不表示现有脚本无需把目标对象、目标区域和成功 predicate 泛化后即可逐任务直接运行。`PnP_long_terms` 在此基础上增加调度与状态更新；`human_skill` 还需要姿态/接触轨迹规划。

## 产物

- `classification_manifest.json`：完整 120 项、分类统计、metadata SHA-256。
- `all_tasks.csv`：便于筛选和人工审阅。
- 每个分类目录中的 `tasks.json`、`tasks.txt` 和 `README.md`：供三个规划策略分别消费。
- `classify_tasks.py`：无 Isaac Sim 依赖，可重新生成并严格校验 120 项覆盖。

生成命令：

```bash
python3 task_classification/classify_tasks.py \
  --metadata /share/maochuan/code/RoboLab/robolab/tasks/_metadata/task_metadata.json
```

Metadata SHA-256: `ad7553707eed0d945e98ca4a5fdd8277eb31eecf5b2b64217a74debc47abb654`
