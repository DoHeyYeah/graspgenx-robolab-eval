"""Successful-only trajectory collection loop.

The environment and recorder are injected so this module can be unit-tested
without importing Isaac Sim.  RoboLab-specific setup lives in ``collect_success.py``.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .base import ControlPolicy, PolicyExhaustedError
from .classification import TaskClassification
from .types import PolicyContext


@dataclass(frozen=True)
class CollectionConfig:
    num_successes: int = 1
    max_attempts: int = 20
    seed_base: int = 0
    hdf5_filename: str = "successful_trajectories.hdf5"
    attempt_manifest_filename: str = "collection_manifest.json"

    def __post_init__(self) -> None:
        if self.num_successes <= 0:
            raise ValueError("num_successes must be positive")
        if self.max_attempts < self.num_successes:
            raise ValueError("max_attempts must be >= num_successes")
        if Path(self.hdf5_filename).name != self.hdf5_filename:
            raise ValueError("hdf5_filename must be a basename")


@dataclass(frozen=True)
class AttemptResult:
    attempt_index: int
    seed: int
    success: bool
    termination_step: int | None
    executed_steps: int
    saved_demo_index: int | None
    failure_reason: str | None
    program_exhausted_at_step: int | None
    phase_counts: dict[str, int]
    phase_transitions: list[dict[str, Any]]
    elapsed_seconds: float


@dataclass(frozen=True)
class CollectionSummary:
    task_name: str
    category: str
    requested_successes: int
    collected_successes: int
    attempts_used: int
    complete: bool
    output_hdf5: str
    attempts: list[AttemptResult] = field(default_factory=list)


def _default_action_adapter(action: np.ndarray, env: Any) -> Any:
    import torch

    return torch.as_tensor(action, dtype=torch.float32, device=env.device).unsqueeze(0)


class SuccessfulTrajectoryCollector:
    """Run attempts and retain only episodes accepted by RoboLab success terms."""

    def __init__(
        self,
        *,
        env: Any,
        env_cfg: Any,
        policy: ControlPolicy,
        task: TaskClassification,
        output_dir: Path,
        config: CollectionConfig,
        action_adapter: Callable[[np.ndarray, Any], Any] = _default_action_adapter,
    ) -> None:
        if getattr(env, "num_envs", 1) != 1:
            raise ValueError("SuccessfulTrajectoryCollector currently requires num_envs=1")
        if task.category != policy.category:
            raise ValueError(
                f"Policy/category mismatch: task={task.category}, policy={policy.category}"
            )
        self.env = env
        self.env_cfg = env_cfg
        self.policy = policy
        self.task = task
        self.output_dir = output_dir
        self.config = config
        self.action_adapter = action_adapter
        self.recorder = getattr(env, "recorder_manager", None)
        if self.recorder is None:
            raise ValueError("RoboLab recorder_manager is required for trajectory collection")

    def _validate_recorder(self) -> None:
        mode = getattr(getattr(self.recorder, "cfg", None), "dataset_export_mode", None)
        if "SUCCEEDED_ONLY" not in str(mode):
            raise ValueError(
                "Recorder must use DatasetExportMode.EXPORT_SUCCEEDED_ONLY; "
                f"got {mode!r}"
            )
        # Streaming writes happen before success is known. Disable them so a
        # failed attempt cannot create samples in the successful trajectory file.
        self.recorder.set_flush_interval(0)

    def _action_dim(self) -> int:
        manager_dim = getattr(
            getattr(self.env, "action_manager", None), "total_action_dim", None
        )
        if manager_dim:
            return int(manager_dim)
        return int(self.env.action_space.shape[-1])

    def _write_manifest(self, summary: CollectionSummary) -> None:
        payload = asdict(summary)
        payload["schema_version"] = 1
        payload["classification_source_file"] = self.task.source_file
        payload["scene"] = self.task.scene
        payload["instruction"] = getattr(
            self.env_cfg, "instruction", self.task.instruction
        )
        path = self.output_dir / self.config.attempt_manifest_filename
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    def collect(self) -> CollectionSummary:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._validate_recorder()
        self.recorder.set_hdf5_file(self.config.hdf5_filename)

        successes = 0
        attempts: list[AttemptResult] = []
        stop_after_attempt = False
        for attempt_index in range(self.config.max_attempts):
            if successes >= self.config.num_successes or stop_after_attempt:
                break
            seed = self.config.seed_base + attempt_index
            started = time.perf_counter()
            phase_counts: Counter[str] = Counter()
            transitions: list[dict[str, Any]] = []
            last_phase: tuple[int, str] | None = None
            exhausted_at: int | None = None
            failure_reason: str | None = None
            success = False
            termination_step: int | None = None
            executed_steps = 0

            # Re-arm the same demo index until an attempt succeeds. Failed
            # attempts never consume an index in the successful-only HDF5 file.
            self.env.reset_eval_state()
            self.recorder.clear(env_ids=[0])
            self.recorder.set_episode_index(successes, env_ids=[0])

            try:
                observation, _ = self.env.reset(seed=seed)
                context = PolicyContext(
                    task_name=self.task.task_name,
                    category=self.task.category,
                    attempt_index=attempt_index,
                    seed=seed,
                    instruction=getattr(
                        self.env_cfg, "instruction", self.task.instruction
                    ),
                    action_dim=self._action_dim(),
                    metadata={"scene": self.task.scene},
                )
                self.policy.reset(context, env=self.env, env_cfg=self.env_cfg)

                for step_index in range(int(self.env.max_episode_length)):
                    control = self.policy.act(observation)
                    if len(control.action) != context.action_dim:
                        raise ValueError(
                            f"Policy returned action dim {len(control.action)}, "
                            f"environment expects {context.action_dim}"
                        )
                    phase_counts[control.phase] += 1
                    phase_key = (control.primitive_index, control.phase)
                    if phase_key != last_phase:
                        transitions.append(
                            {
                                "step": step_index,
                                "primitive_index": control.primitive_index,
                                "phase": control.phase,
                            }
                        )
                        last_phase = phase_key
                    if control.program_exhausted and exhausted_at is None:
                        exhausted_at = step_index

                    action = self.action_adapter(control.action, self.env)
                    observation, _, _, _, _ = self.env.step(action)
                    executed_steps = step_index + 1
                    if self.env.all_terminated:
                        break

                env_result = self.env.get_env_results()[0]
                success = env_result.get("success") is True
                termination_step = env_result.get("step")
                if success:
                    # RoboLab normally auto-exports on termination; this call is
                    # idempotent because the manager clears the pending index.
                    self.recorder.export_episodes(env_ids=[0])
                elif termination_step is None:
                    failure_reason = "episode_did_not_terminate"
                else:
                    failure_reason = "task_timeout_or_failure"
            except PolicyExhaustedError as exc:
                failure_reason = f"plan_exhausted: {exc}"
                stop_after_attempt = True
            except Exception as exc:
                failure_reason = f"control_error: {type(exc).__name__}: {exc}"

            saved_demo_index = successes if success else None
            if success:
                successes += 1
            else:
                # EXPORT_SUCCEEDED_ONLY skips the write but RoboLab's manager
                # intentionally retains the failed buffer. Discard it explicitly
                # before the next attempt.
                self.recorder.clear(env_ids=[0])

            attempts.append(
                AttemptResult(
                    attempt_index=attempt_index,
                    seed=seed,
                    success=success,
                    termination_step=termination_step,
                    executed_steps=executed_steps,
                    saved_demo_index=saved_demo_index,
                    failure_reason=failure_reason,
                    program_exhausted_at_step=exhausted_at,
                    phase_counts=dict(sorted(phase_counts.items())),
                    phase_transitions=transitions,
                    elapsed_seconds=round(time.perf_counter() - started, 6),
                )
            )
            partial = CollectionSummary(
                task_name=self.task.task_name,
                category=self.task.category,
                requested_successes=self.config.num_successes,
                collected_successes=successes,
                attempts_used=len(attempts),
                complete=successes >= self.config.num_successes,
                output_hdf5=str(
                    (self.output_dir / self.config.hdf5_filename).resolve()
                ),
                attempts=attempts,
            )
            self._write_manifest(partial)

        summary = CollectionSummary(
            task_name=self.task.task_name,
            category=self.task.category,
            requested_successes=self.config.num_successes,
            collected_successes=successes,
            attempts_used=len(attempts),
            complete=successes >= self.config.num_successes,
            output_hdf5=str((self.output_dir / self.config.hdf5_filename).resolve()),
            attempts=attempts,
        )
        self._write_manifest(summary)
        return summary
