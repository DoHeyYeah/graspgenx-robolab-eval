"""Controller for human-video-derived, retargeted absolute-IK trajectories."""

from __future__ import annotations

from typing import Any

from .actions import ActionFrame
from .plans import PlanProvider
from .program import ActionProgramPolicy
from .types import PolicyContext


class HumanSkillPolicy(ActionProgramPolicy):
    category = "human_skill"

    def __init__(self, provider: PlanProvider) -> None:
        super().__init__()
        self.provider = provider
        self.plan_metadata: dict[str, Any] = {}

    def reset(
        self,
        context: PolicyContext,
        *,
        env: Any | None = None,
        env_cfg: Any | None = None,
    ) -> None:
        if context.category != self.category:
            raise ValueError(
                f"HumanSkillPolicy cannot control category {context.category}"
            )
        plan = self.provider.human_plan(context, env=env, env_cfg=env_cfg)
        self.plan_metadata = dict(plan.metadata)
        labels = plan.phase_labels or tuple("human_replay" for _ in plan.actions)
        self._set_program(
            [
                ActionFrame(action=action, steps=1, phase=labels[index])
                for index, action in enumerate(plan.actions)
            ]
        )
