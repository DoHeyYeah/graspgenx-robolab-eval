#!/usr/bin/env python3
"""Split the 120 RoboLab benchmark tasks into planning-strategy packages.

This script is deliberately independent of Isaac Sim / Isaac Lab.  It reads the
pre-generated RoboLab task metadata JSON and joins it with a reviewed, explicit
classification.  The explicit list is intentional: ``num_subtasks`` counts
predicate stages, not necessarily robot pick-and-place executions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any


CATEGORY_PNP = "PnP"
CATEGORY_LONG = "PnP_long_terms"
CATEGORY_HUMAN = "human_skill"
CATEGORIES = (CATEGORY_PNP, CATEGORY_LONG, CATEGORY_HUMAN)

# Exactly one object has to be manipulated.  The goal may be containment,
# support, relative placement, stacking one object on another, or pick/lift.
PNP_TASKS = {
    "BananaInBowlTask",
    "BananaOnPlateTask",
    "BananasInBinOneMoreTask",
    "BananasInBinThreeTotalTask",
    "BananasInCrateTask",
    "BigPumpkinInBinTask",
    "BowlInBinTask",
    "BowlStackingLeftOnRightTask",
    "BowlStackingRightOnLeftTask",
    "ButterAboveRaisinTask",
    "CannedFoodInBinTask",
    "ClampInRightBinTask",
    "CoffeePotInBinTask",
    "CookingPickPastaToolTask",
    "FoodPacking1BoxesTask",
    "FoodPacking1CansTask",
    "FruitsMovingOrangeOrLimeTask",
    "FruitsMovingTask",
    "FruitsOnionTask",
    "FruitsOnionToPlateTask",
    "GrabABagelTask",
    "GrabAFruitTask",
    "KeyboardOutOfBinTask",
    "LargerObjectRaisinBoxInBinTask",
    "MarkerInMugTask",
    "MouseOnKeyboardTask",
    "MustardAboveRaisinTask",
    "MustardInLeftBinTask",
    "MustardInRightBinTask",
    "OneBottleInSquarePailTask",
    "OneBottleOnShelfTask",
    "PhoneOrRemoteInBinTask",
    "PickDrillTask",
    "PickGlassesTask",
    "PickOrangeObjectTask",
    "PickUpBluePitcherTask",
    "PickUpGreenObjectTask",
    "PinkSpoonInPotTask",
    "PutBowlOnShelfTopTask",
    "RubiksCubeBehindBowlTask",
    "RubiksCubeInFrontOfBowlTask",
    "RubiksCubeLeftOfBowlTask",
    "RubiksCubeOrBananaTask",
    "RubiksCubeRightOfBowlTask",
    "RubiksCubeTask",
    "SauceBottlesCrateTask",
    "SmallerObjectButterInBinTask",
    "SmallPumpkinInBinTask",
    "SmartphoneInBinTask",
    "SpoonInMugTask",
    "StackWhiteMugsTask",
    "StackYellowOnRedTask",
    "TakeMeasuringSpoonOutTask",
    "TakeSpatulaOffShelfTask",
    "ThrowAwayAppleTask",
    "ToolsPickingDrillTask",
    "ToolsPickingHammerTask",
    "ToyInBinTask",
    "WhiteMugInCenterOfTableTask",
    "WoodSpatulaToBowlTask",
    "YogurtInBowlTask",
}

# These use object_upright as the actual success predicate.  A grasp-transfer-
# release PnP primitive that preserves the grasp orientation is insufficient;
# planning must reason about changing object orientation and stable placement.
HUMAN_SKILL_TASKS = {
    "ReorientAllMugsTask",
    "ReorientJugTask",
    "ReorientRedMugTask",
    "ReorientWhiteMugsTask",
}

HUMAN_REASONS = {
    "ReorientAllMugsTask": (
        "Success calls object_upright(logical='all') for all mugs; three initially "
        "non-upright mugs must be reoriented and stably released."
    ),
    "ReorientJugTask": (
        "Success calls object_upright for the tipped utility jug; the goal is an "
        "orientation change rather than a source-to-target translation."
    ),
    "ReorientRedMugTask": (
        "Success calls object_upright for the red mug, with the opening facing up."
    ),
    "ReorientWhiteMugsTask": (
        "Success calls object_upright for both white mugs; the sideways mug must be "
        "turned upright."
    ),
}

SPECIAL_NOTES = {
    "BananasInCrateTask": (
        "Although the instruction says two bananas, the scene already contains one; "
        "the success condition chooses one of the remaining bananas (one PnP)."
    ),
    "BananasInBinThreeTotalTask": (
        "The scene already contains two bananas in the bin; success requires adding "
        "one of the remaining bananas (one PnP)."
    ),
    "StackWhiteMugsTask": (
        "Classified from code, not wording: success uses stacked() (contact plus "
        "above/bottom geometry) and does not call object_upright. Only one mug is moved."
    ),
    "FoodPackingByColorTask": (
        "The termination predicate requires coffee_can in bin_a06 and mustard plus "
        "sugar_box in bin_b03. The task's subtask annotations disagree with those "
        "containers, so a planner must follow the termination predicate."
    ),
    "ToolOrganizationBothTask": (
        "The success term currently checks only both hammers in right_bin; the textual "
        "'do not touch anything else' constraint is not enforced by the termination."
    ),
}

DEFAULT_METADATA = Path(
    "/share/maochuan/code/RoboLab/robolab/tasks/_metadata/task_metadata.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA,
        help="RoboLab task_metadata.json (does not import RoboLab or Isaac Sim)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory in which to create the three category packages",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print counts without writing files",
    )
    return parser.parse_args()


def load_metadata(path: Path) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    names = [item.get("task_name") for item in data]
    if len(data) != 120:
        raise ValueError(f"Expected exactly 120 tasks, found {len(data)} in {path}")
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Every metadata entry must have a non-empty task_name")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate task names: {duplicates}")
    return data, hashlib.sha256(raw).hexdigest()


def classify(all_names: set[str]) -> dict[str, str]:
    overlap = PNP_TASKS & HUMAN_SKILL_TASKS
    if overlap:
        raise ValueError(f"Tasks occur in two explicit categories: {sorted(overlap)}")
    unknown_explicit = (PNP_TASKS | HUMAN_SKILL_TASKS) - all_names
    if unknown_explicit:
        raise ValueError(
            "Explicit classification contains names absent from metadata: "
            f"{sorted(unknown_explicit)}"
        )

    result: dict[str, str] = {}
    for name in all_names:
        if name in HUMAN_SKILL_TASKS:
            result[name] = CATEGORY_HUMAN
        elif name in PNP_TASKS:
            result[name] = CATEGORY_PNP
        else:
            # After explicitly reviewing all single-manipulation and orientation
            # tasks, the remainder require two or more PnP executions.
            result[name] = CATEGORY_LONG
    if set(result) != all_names or len(result) != 120:
        raise AssertionError("Classification is not a complete 120-task partition")
    return result


def reason_for(task: dict[str, Any], category: str) -> str:
    name = task["task_name"]
    if category == CATEGORY_HUMAN:
        return HUMAN_REASONS[name]
    if category == CATEGORY_PNP:
        reason = (
            "One manipulated object; the coded goal is reachable with one "
            "grasp-transfer-release (or grasp-lift) execution."
        )
    else:
        reason = (
            "The coded goal requires multiple objects or multiple placement stages; "
            "repeat the PnP primitive while preserving task state/order."
        )
    if name in SPECIAL_NOTES:
        reason += " " + SPECIAL_NOTES[name]
    return reason


def enrich(
    tasks: list[dict[str, Any]], categories: dict[str, str]
) -> list[dict[str, Any]]:
    rows = []
    for task in sorted(tasks, key=lambda item: item["task_name"]):
        category = categories[task["task_name"]]
        rows.append(
            {
                "task_name": task["task_name"],
                "category": category,
                "instruction": task.get("instruction", ""),
                "scene": task.get("scene", ""),
                "source_file": task.get("filename", ""),
                "attributes": task.get("attributes", ""),
                "metadata_num_subtasks": task.get("num_subtasks"),
                "metadata_num_sequential_stages": task.get(
                    "num_sequential_stages"
                ),
                "subtasks": task.get("subtasks", ""),
                "classification_reason": reason_for(task, category),
                "review_note": SPECIAL_NOTES.get(task["task_name"], ""),
            }
        )
    return rows


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def csv_text(rows: list[dict[str, Any]]) -> str:
    fields = [
        "task_name",
        "category",
        "instruction",
        "scene",
        "source_file",
        "attributes",
        "metadata_num_subtasks",
        "metadata_num_sequential_stages",
        "subtasks",
        "classification_reason",
        "review_note",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def package_readme(category: str, rows: list[dict[str, Any]]) -> str:
    definitions = {
        CATEGORY_PNP: (
            "单次 PnP：只需操作一个物体；目标可以是容器、平面、相对位置、"
            "单层堆叠，或只抓起/抬起。"
        ),
        CATEGORY_LONG: (
            "多次 PnP：需要操作多个物体或完成多个放置阶段；规划器必须在每次"
            " PnP 后更新状态，并在任务要求时保持顺序。"
        ),
        CATEGORY_HUMAN: (
            "非纯 PnP：成功条件显式要求物体 upright，需规划姿态改变和稳定释放；"
            "建议参考人类视频。"
        ),
    }
    lines = [
        f"# {category}",
        "",
        definitions[category],
        "",
        f"任务数：**{len(rows)}**。详细字段见 `tasks.json`，逐行名称见 `tasks.txt`。",
        "",
        "| # | Task | Instruction |",
        "|---:|---|---|",
    ]
    for index, row in enumerate(rows, 1):
        instruction = str(row["instruction"]).replace("|", "\\|")
        lines.append(f"| {index} | `{row['task_name']}` | {instruction} |")
    return "\n".join(lines) + "\n"


def root_readme(counts: dict[str, int], metadata: Path, digest: str) -> str:
    return f"""# RoboLab 120-task planning classification

该目录把 RoboLab benchmark 的 120 个任务按规划能力分成互斥且完备的三类：

| Category | Count | Definition |
|---|---:|---|
| `PnP` | {counts[CATEGORY_PNP]} | 一个被操作物体，一次抓取-转移-释放（或抓取-抬起） |
| `PnP_long_terms` | {counts[CATEGORY_LONG]} | 多个物体或多个阶段，需要重复 PnP 并维护状态/顺序 |
| `human_skill` | {counts[CATEGORY_HUMAN]} | 成功条件显式要求 upright 姿态，纯平移式 PnP 不足 |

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
python3 task_classification/classify_tasks.py \\
  --metadata {metadata}
```

Metadata SHA-256: `{digest}`
"""


def write_outputs(
    output_dir: Path,
    rows: list[dict[str, Any]],
    metadata: Path,
    digest: str,
) -> dict[str, int]:
    grouped = {
        category: [row for row in rows if row["category"] == category]
        for category in CATEGORIES
    }
    counts = {category: len(items) for category, items in grouped.items()}
    if sum(counts.values()) != 120 or any(count == 0 for count in counts.values()):
        raise AssertionError(f"Invalid category counts: {counts}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "source_metadata": str(metadata.resolve()),
        "source_metadata_sha256": digest,
        "total_tasks": len(rows),
        "counts": counts,
        "categories": {
            category: [row["task_name"] for row in grouped[category]]
            for category in CATEGORIES
        },
        "tasks": rows,
    }
    (output_dir / "classification_manifest.json").write_text(
        json_text(manifest), encoding="utf-8"
    )
    (output_dir / "all_tasks.csv").write_text(csv_text(rows), encoding="utf-8")
    (output_dir / "README.md").write_text(
        root_readme(counts, metadata, digest), encoding="utf-8"
    )

    for category, items in grouped.items():
        category_dir = output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        (category_dir / "tasks.json").write_text(json_text(items), encoding="utf-8")
        (category_dir / "tasks.txt").write_text(
            "".join(f"{row['task_name']}\n" for row in items), encoding="utf-8"
        )
        (category_dir / "README.md").write_text(
            package_readme(category, items), encoding="utf-8"
        )
    return counts


def main() -> int:
    args = parse_args()
    tasks, digest = load_metadata(args.metadata)
    categories = classify({task["task_name"] for task in tasks})
    rows = enrich(tasks, categories)
    counts = {category: sum(row["category"] == category for row in rows) for category in CATEGORIES}
    if args.dry_run:
        print(json.dumps({"total": len(rows), "counts": counts}, indent=2))
        return 0
    written_counts = write_outputs(args.output_dir, rows, args.metadata, digest)
    print(json.dumps({"total": len(rows), "counts": written_counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
