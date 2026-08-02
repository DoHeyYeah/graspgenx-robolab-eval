"""Single primitive pick-and-place controller."""

from __future__ import annotations

from typing import Any, Sequence

from .actions import waypoints_to_frames
from .plans import PlanProvider
from .program import ActionProgramPolicy
from .types import PolicyContext


class PnPPolicy(ActionProgramPolicy):
    category = "PnP"

    def __init__(
        self,
        provider: PlanProvider,
        *,
        eef_offset_wxyz: Sequence[float],
    ) -> None:
        super().__init__()
        self.provider = provider
        self.eef_offset_wxyz = tuple(float(value) for value in eef_offset_wxyz)
        self.plan_metadata: dict[str, Any] = {}

    def reset(
        self,
        context: PolicyContext,
        *,
        env: Any | None = None,
        env_cfg: Any | None = None,
    ) -> None:
        if context.category != self.category:
            raise ValueError(f"PnPPolicy cannot control category {context.category}")
        plan = self.provider.pnp_plan(context, env=env, env_cfg=env_cfg)
        if len(plan.primitives) != 1:
            raise ValueError(
                f"PnP plan must contain exactly one primitive, got {len(plan.primitives)}"
            )
        self.plan_metadata = dict(plan.metadata)
        self._set_program(
            waypoints_to_frames(
                plan.primitives[0].waypoints,
                eef_offset_wxyz=self.eef_offset_wxyz,
                primitive_index=0,
            )
        )
