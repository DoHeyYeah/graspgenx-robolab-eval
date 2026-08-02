"""Classification-driven policy construction."""

from __future__ import annotations

from typing import Sequence

from .base import ControlPolicy
from .human_skill import HumanSkillPolicy
from .plans import PlanProvider
from .pnp import PnPPolicy
from .pnp_long_terms import PnPLongTermsPolicy


def create_policy(
    category: str,
    provider: PlanProvider,
    *,
    eef_offset_wxyz: Sequence[float],
) -> ControlPolicy:
    if category == "PnP":
        return PnPPolicy(provider, eef_offset_wxyz=eef_offset_wxyz)
    if category == "PnP_long_terms":
        return PnPLongTermsPolicy(provider, eef_offset_wxyz=eef_offset_wxyz)
    if category == "human_skill":
        return HumanSkillPolicy(provider)
    raise ValueError(f"Unknown planning category: {category}")
