"""Reusable finite action-program controller."""

from __future__ import annotations

from typing import Any, Sequence

from .actions import ActionFrame
from .base import ControlPolicy
from .types import PolicyContext, PolicyStep


class ActionProgramPolicy(ControlPolicy):
    def __init__(self) -> None:
        self._frames: list[ActionFrame] = []
        self._frame_index = 0
        self._step_in_frame = 0
        self._last: ActionFrame | None = None

    def _set_program(self, frames: Sequence[ActionFrame]) -> None:
        if not frames:
            raise ValueError("Action program must contain at least one frame")
        self._frames = list(frames)
        self._frame_index = 0
        self._step_in_frame = 0
        self._last = None

    def reset(
        self,
        context: PolicyContext,
        *,
        env: Any | None = None,
        env_cfg: Any | None = None,
    ) -> None:
        del context, env, env_cfg
        raise NotImplementedError

    def act(self, observation: Any) -> PolicyStep:
        del observation
        if not self._frames:
            raise RuntimeError("Policy must be reset before act()")
        if self._frame_index >= len(self._frames):
            assert self._last is not None
            return PolicyStep(
                action=self._last.action.copy(),
                phase=f"hold:{self._last.phase}",
                primitive_index=self._last.primitive_index,
                program_exhausted=True,
            )

        frame = self._frames[self._frame_index]
        self._last = frame
        result = PolicyStep(
            action=frame.action.copy(),
            phase=frame.phase,
            primitive_index=frame.primitive_index,
            program_exhausted=False,
        )
        self._step_in_frame += 1
        if self._step_in_frame >= frame.steps:
            self._frame_index += 1
            self._step_in_frame = 0
        return result
