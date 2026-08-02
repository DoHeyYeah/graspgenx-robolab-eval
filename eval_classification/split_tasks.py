#!/usr/bin/env python3
"""Create the fixed 80/40 RoboLab train/test evaluation split.

The split is stratified jointly by planning category and RoboLab difficulty.
Tasks sharing the same scene are kept in the same split to reduce visual-layout
leakage.  This script only reads JSON files and does not import Isaac Sim,
Isaac Lab, or RoboLab.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any


PLANNING_CATEGORIES = ("PnP", "PnP_long_terms", "human_skill")
DIFFICULTIES = ("simple", "moderate", "complex")

# Selected as whole scene groups.  The resulting 40 tasks exactly match the
# desired 1/3 test allocation in every non-empty (planning, difficulty) stratum.
TEST_SCENES = {
    "banana_bowl.usda",
    "bin_mug_mustard_marker_bowl.usda",
    "blue.usda",
    "cartons_in_crate.usda",
    "clutter_fruit_bottle_bluebin.usda",
    "foodpacking_1bin_2box_2can.usda",
    "foodpacking_1bin_3box_3can.usda",
    "fruits_in_basket.usda",
    "fruits_out_of_basket.usda",
    "mugs4_measuringcup_drill_bowl.usda",
    "rubiks_cube_banana_bowl_mug_bin.usda",
    "shelf_mugs_jug_bowl.usda",
    "wire_shelf_mugs_plate_spatula.usda",
    "workdesk_bin.usda",
}

EXPECTED_TEST_STRATA = {
    ("PnP", "simple"): 15,
    ("PnP", "moderate"): 5,
    ("PnP", "complex"): 0,
    ("PnP_long_terms", "simple"): 6,
    ("PnP_long_terms", "moderate"): 7,
    ("PnP_long_terms", "complex"): 5,
    ("human_skill", "simple"): 0,
    ("human_skill", "moderate"): 1,
    ("human_skill", "complex"): 1,
}

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLASSIFICATION = REPO_ROOT / "task_classification" / "classification_manifest.json"
DEFAULT_METADATA = Path(
    "/share/maochuan/code/RoboLab/robolab/tasks/_metadata/task_metadata.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--classification",
        type=Path,
        default=DEFAULT_CLASSIFICATION,
        help="The 120-task planning classification manifest",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA,
        help="RoboLab task_metadata.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory in which to create train/ and test/ packages",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print statistics without writing files",
    )
    return parser.parse_args()


def read_json_with_hash(path: Path) -> tuple[Any, str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def build_rows(
    classification: dict[str, Any], metadata: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if classification.get("total_tasks") != 120:
        raise ValueError("Classification manifest must contain exactly 120 tasks")
    if len(metadata) != 120:
        raise ValueError(f"Expected 120 metadata entries, found {len(metadata)}")

    categories = {
        item["task_name"]: item["category"] for item in classification["tasks"]
    }
    meta_by_name = {item["task_name"]: item for item in metadata}
    if len(categories) != 120 or len(meta_by_name) != 120:
        raise ValueError("Duplicate task names in classification or metadata")
    if categories.keys() != meta_by_name.keys():
        missing_from_metadata = sorted(categories.keys() - meta_by_name.keys())
        missing_from_classification = sorted(meta_by_name.keys() - categories.keys())
        raise ValueError(
            "Task-name mismatch: "
            f"missing_from_metadata={missing_from_metadata}, "
            f"missing_from_classification={missing_from_classification}"
        )

    unknown_categories = set(categories.values()) - set(PLANNING_CATEGORIES)
    if unknown_categories:
        raise ValueError(f"Unknown planning categories: {sorted(unknown_categories)}")

    rows = []
    for name in sorted(meta_by_name):
        item = meta_by_name[name]
        difficulty = item.get("difficulty_label")
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"Unknown difficulty for {name}: {difficulty!r}")
        split = "test" if item["scene"] in TEST_SCENES else "train"
        rows.append(
            {
                "task_name": name,
                "split": split,
                "planning_category": categories[name],
                "difficulty": difficulty,
                "instruction": item.get("instruction", ""),
                "scene": item.get("scene", ""),
                "source_file": item.get("filename", ""),
                "attributes": item.get("attributes", ""),
                "metadata_num_subtasks": item.get("num_subtasks"),
                "metadata_num_sequential_stages": item.get(
                    "num_sequential_stages"
                ),
                "subtasks": item.get("subtasks", ""),
            }
        )
    validate_split(rows)
    return rows


def cross_counts(rows: list[dict[str, Any]]) -> dict[tuple[str, str], int]:
    counts = Counter(
        (row["planning_category"], row["difficulty"]) for row in rows
    )
    return {
        (category, difficulty): counts[(category, difficulty)]
        for category in PLANNING_CATEGORIES
        for difficulty in DIFFICULTIES
    }


def validate_split(rows: list[dict[str, Any]]) -> None:
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    if len(rows) != 120 or len(train) != 80 or len(test) != 40:
        raise ValueError(
            f"Expected total/train/test = 120/80/40, got "
            f"{len(rows)}/{len(train)}/{len(test)}"
        )
    if len({row["task_name"] for row in rows}) != 120:
        raise ValueError("Train/test split contains duplicate task names")

    train_scenes = {row["scene"] for row in train}
    test_scenes = {row["scene"] for row in test}
    scene_overlap = train_scenes & test_scenes
    if scene_overlap:
        raise ValueError(f"Scenes leak across splits: {sorted(scene_overlap)}")
    if test_scenes != TEST_SCENES:
        raise ValueError(
            "Selected test scenes do not match metadata: "
            f"missing={sorted(TEST_SCENES - test_scenes)}, "
            f"unexpected={sorted(test_scenes - TEST_SCENES)}"
        )

    actual_test_strata = cross_counts(test)
    if actual_test_strata != EXPECTED_TEST_STRATA:
        raise ValueError(
            "Test stratum counts changed; review the split before accepting new "
            f"metadata. expected={EXPECTED_TEST_STRATA}, actual={actual_test_strata}"
        )

    # Both sides must cover all three observed difficulties and all planning
    # categories.  Empty global combinations such as (PnP, complex) are fine.
    for split_name, split_rows in (("train", train), ("test", test)):
        observed_difficulties = {row["difficulty"] for row in split_rows}
        observed_categories = {row["planning_category"] for row in split_rows}
        if observed_difficulties != set(DIFFICULTIES):
            raise ValueError(
                f"{split_name} does not cover every difficulty: "
                f"{sorted(observed_difficulties)}"
            )
        if observed_categories != set(PLANNING_CATEGORIES):
            raise ValueError(
                f"{split_name} does not cover every planning category: "
                f"{sorted(observed_categories)}"
            )


def serializable_cross_counts(
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, int]]:
    counts = cross_counts(rows)
    return {
        category: {
            difficulty: counts[(category, difficulty)]
            for difficulty in DIFFICULTIES
        }
        for category in PLANNING_CATEGORIES
    }


def split_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for split in ("train", "test"):
        items = [row for row in rows if row["split"] == split]
        stats[split] = {
            "total": len(items),
            "num_scenes": len({row["scene"] for row in items}),
            "by_planning_category": dict(
                sorted(Counter(row["planning_category"] for row in items).items())
            ),
            "by_difficulty": {
                difficulty: sum(row["difficulty"] == difficulty for row in items)
                for difficulty in DIFFICULTIES
            },
            "planning_by_difficulty": serializable_cross_counts(items),
        }
    return stats


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def csv_text(rows: list[dict[str, Any]]) -> str:
    fields = [
        "task_name",
        "split",
        "planning_category",
        "difficulty",
        "instruction",
        "scene",
        "source_file",
        "attributes",
        "metadata_num_subtasks",
        "metadata_num_sequential_stages",
        "subtasks",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def split_readme(split: str, rows: list[dict[str, Any]]) -> str:
    stats = split_statistics(rows)[split]
    items = [row for row in rows if row["split"] == split]
    lines = [
        f"# {split} split",
        "",
        f"任务数：**{stats['total']}**；场景数：**{stats['num_scenes']}**。",
        "",
        "## Distribution",
        "",
        "| Planning category | Simple | Moderate | Complex | Total |",
        "|---|---:|---:|---:|---:|",
    ]
    for category in PLANNING_CATEGORIES:
        values = stats["planning_by_difficulty"][category]
        total = sum(values.values())
        lines.append(
            f"| `{category}` | {values['simple']} | {values['moderate']} | "
            f"{values['complex']} | {total} |"
        )
    lines.extend(
        [
            "",
            "## Tasks",
            "",
            "| # | Task | Planning | Difficulty | Scene |",
            "|---:|---|---|---|---|",
        ]
    )
    for index, row in enumerate(items, 1):
        lines.append(
            f"| {index} | `{row['task_name']}` | `{row['planning_category']}` | "
            f"`{row['difficulty']}` | `{row['scene']}` |"
        )
    return "\n".join(lines) + "\n"


def root_readme(stats: dict[str, Any]) -> str:
    train = stats["train"]
    test = stats["test"]
    lines = [
        "# RoboLab train/test split",
        "",
        "固定划分：训练集 80 个任务，测试集 40 个任务。划分同时考虑规划类别和 "
        "RoboLab 难度，并把共享同一 `.usda` 场景的任务放在同一侧，避免同场景布局泄漏。",
        "",
        "| Split | Tasks | Scenes | Simple | Moderate | Complex |",
        "|---|---:|---:|---:|---:|---:|",
        f"| train | {train['total']} | {train['num_scenes']} | "
        f"{train['by_difficulty']['simple']} | {train['by_difficulty']['moderate']} | "
        f"{train['by_difficulty']['complex']} |",
        f"| test | {test['total']} | {test['num_scenes']} | "
        f"{test['by_difficulty']['simple']} | {test['by_difficulty']['moderate']} | "
        f"{test['by_difficulty']['complex']} |",
        "",
        "## Joint distribution",
        "",
        "| Split | Planning category | Simple | Moderate | Complex | Total |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split_name in ("train", "test"):
        split_stats = stats[split_name]
        for category in PLANNING_CATEGORIES:
            values = split_stats["planning_by_difficulty"][category]
            lines.append(
                f"| {split_name} | `{category}` | {values['simple']} | "
                f"{values['moderate']} | {values['complex']} | {sum(values.values())} |"
            )
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `split_manifest.json`: 完整任务、统计、输入文件哈希和测试场景。",
            "- `all_tasks.csv`: 便于检查和筛选的完整表格。",
            "- `train/`、`test/`: 各自的 `tasks.json`、`tasks.txt` 和说明。",
            "- `split_tasks.py`: 无 Isaac Sim 依赖的生成和严格校验脚本。",
            "",
            "重新生成：",
            "",
            "```bash",
            "python3 eval_classification/split_tasks.py",
            "```",
            "",
            "脚本会检查：120 项完整覆盖、80/40 数量、无任务重复、无场景交叉、"
            "联合分层数量，以及训练/测试两侧都覆盖三种难度和三种规划类别。",
        ]
    )
    return "\n".join(lines) + "\n"


def write_outputs(
    output_dir: Path,
    rows: list[dict[str, Any]],
    classification_path: Path,
    classification_hash: str,
    metadata_path: Path,
    metadata_hash: str,
) -> dict[str, Any]:
    stats = split_statistics(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "source_classification": str(classification_path.resolve()),
        "source_classification_sha256": classification_hash,
        "source_metadata": str(metadata_path.resolve()),
        "source_metadata_sha256": metadata_hash,
        "split_policy": {
            "train_tasks": 80,
            "test_tasks": 40,
            "joint_stratification": ["planning_category", "difficulty"],
            "group_by": "scene",
            "scene_disjoint": True,
        },
        "test_scenes": sorted(TEST_SCENES),
        "statistics": stats,
        "tasks": rows,
    }
    (output_dir / "split_manifest.json").write_text(
        json_text(manifest), encoding="utf-8"
    )
    (output_dir / "all_tasks.csv").write_text(csv_text(rows), encoding="utf-8")
    (output_dir / "README.md").write_text(root_readme(stats), encoding="utf-8")

    for split in ("train", "test"):
        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        items = [row for row in rows if row["split"] == split]
        (split_dir / "tasks.json").write_text(json_text(items), encoding="utf-8")
        (split_dir / "tasks.txt").write_text(
            "".join(f"{row['task_name']}\n" for row in items), encoding="utf-8"
        )
        (split_dir / "README.md").write_text(
            split_readme(split, rows), encoding="utf-8"
        )
    return stats


def main() -> int:
    args = parse_args()
    classification, classification_hash = read_json_with_hash(args.classification)
    metadata, metadata_hash = read_json_with_hash(args.metadata)
    rows = build_rows(classification, metadata)
    stats = split_statistics(rows)
    if not args.dry_run:
        write_outputs(
            args.output_dir,
            rows,
            args.classification,
            classification_hash,
            args.metadata,
            metadata_hash,
        )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
