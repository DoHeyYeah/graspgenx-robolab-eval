"""Multiple-PnP controller with explicit primitive provenance."""

from __future__ import annotations

from typing import Any, Sequence

from .actions import waypoints_to_frames
from .plans import PlanProvider
from .program import ActionProgramPolicy
from .types import PolicyContext


class PnPLongTermsPolicy(ActionProgramPolicy):
    category = "PnP_long_terms"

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
        self.primitive_names: tuple[str, ...] = ()

    def reset(
        self,
        context: PolicyContext,
        *,
        env: Any | None = None,
        env_cfg: Any | None = None,
    ) -> None:
        if context.category != self.category:
            raise ValueError(
                f"PnPLongTermsPolicy cannot control category {context.category}"
            )
        plan = self.provider.pnp_plan(context, env=env, env_cfg=env_cfg)
        if len(plan.primitives) < 2:
            raise ValueError(
                "PnP_long_terms plan must contain at least two PnP primitives"
            )
        self.plan_metadata = dict(plan.metadata)
        self.primitive_names = tuple(primitive.name for primitive in plan.primitives)
        frames = []
        for primitive_index, primitive in enumerate(plan.primitives):
            frames.extend(
                waypoints_to_frames(
                    primitive.waypoints,
                    eef_offset_wxyz=self.eef_offset_wxyz,
                    primitive_index=primitive_index,
                )
            )
        self._set_program(frames)
