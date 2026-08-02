"""Read and validate the reviewed 120-task planning classification."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


VALID_CATEGORIES = {"PnP", "PnP_long_terms", "human_skill"}
DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "task_classification"
    / "classification_manifest.json"
)


@dataclass(frozen=True)
class TaskClassification:
    task_name: str
    category: str
    instruction: str
    scene: str
    source_file: str


class TaskClassificationIndex:
    def __init__(self, entries: dict[str, TaskClassification], source: Path):
        self._entries = entries
        self.source = source

    @classmethod
    def load(cls, path: Path = DEFAULT_MANIFEST) -> "TaskClassificationIndex":
        data = json.loads(path.read_text(encoding="utf-8"))
        tasks = data.get("tasks")
        if data.get("total_tasks") != 120 or not isinstance(tasks, list) or len(tasks) != 120:
            raise ValueError(f"Expected a 120-task classification manifest: {path}")
        entries: dict[str, TaskClassification] = {}
        for item in tasks:
            name = item["task_name"]
            category = item["category"]
            if category not in VALID_CATEGORIES:
                raise ValueError(f"Unknown category {category!r} for {name}")
            if name in entries:
                raise ValueError(f"Duplicate task classification: {name}")
            entries[name] = TaskClassification(
                task_name=name,
                category=category,
                instruction=item.get("instruction", ""),
                scene=item.get("scene", ""),
                source_file=item.get("source_file", ""),
            )
        return cls(entries, path)

    def get(self, task_name: str) -> TaskClassification:
        try:
            return self._entries[task_name]
        except KeyError as exc:
            raise KeyError(
                f"Task {task_name!r} is absent from {self.source}"
            ) from exc

    def category_for(self, task_name: str) -> str:
        return self.get(task_name).category

    def tasks(self, category: str | None = None) -> list[TaskClassification]:
        if category is not None and category not in VALID_CATEGORIES:
            raise ValueError(f"Unknown category: {category}")
        return [
            self._entries[name]
            for name in sorted(self._entries)
            if category is None or self._entries[name].category == category
        ]
