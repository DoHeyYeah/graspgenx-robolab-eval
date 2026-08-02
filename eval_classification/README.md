# RoboLab train/test split

固定划分：训练集 80 个任务，测试集 40 个任务。划分同时考虑规划类别和 RoboLab 难度，并把共享同一 `.usda` 场景的任务放在同一侧，避免同场景布局泄漏。

| Split | Tasks | Scenes | Simple | Moderate | Complex |
|---|---:|---:|---:|---:|---:|
| train | 80 | 33 | 43 | 26 | 11 |
| test | 40 | 14 | 21 | 13 | 6 |

## Joint distribution

| Split | Planning category | Simple | Moderate | Complex | Total |
|---|---|---:|---:|---:|---:|
| train | `PnP` | 31 | 10 | 0 | 41 |
| train | `PnP_long_terms` | 12 | 14 | 11 | 37 |
| train | `human_skill` | 0 | 2 | 0 | 2 |
| test | `PnP` | 15 | 5 | 0 | 20 |
| test | `PnP_long_terms` | 6 | 7 | 5 | 18 |
| test | `human_skill` | 0 | 1 | 1 | 2 |

## Files

- `split_manifest.json`: 完整任务、统计、输入文件哈希和测试场景。
- `all_tasks.csv`: 便于检查和筛选的完整表格。
- `train/`、`test/`: 各自的 `tasks.json`、`tasks.txt` 和说明。
- `split_tasks.py`: 无 Isaac Sim 依赖的生成和严格校验脚本。

重新生成：

```bash
python3 eval_classification/split_tasks.py
```

脚本会检查：120 项完整覆盖、80/40 数量、无任务重复、无场景交叉、联合分层数量，以及训练/测试两侧都覆盖三种难度和三种规划类别。
