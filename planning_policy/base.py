"""Controller protocol shared by all three planning categories."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .types import PolicyContext, PolicyStep


class PolicyExhaustedError(RuntimeError):
    """Raised when no plan/trajectory is available for an attempt."""


class ControlPolicy(ABC):
    """Minimal stateful control interface consumed by the collector.

    Implementations may inspect ``env`` during reset to build a scene-specific
    plan, but ``act`` receives observations only.  This keeps planning separate
    from trajectory recording and makes policies mock-testable without Isaac Sim.
    """

    category: str

    @abstractmethod
    def reset(
        self,
        context: PolicyContext,
        *,
        env: Any | None = None,
        env_cfg: Any | None = None,
    ) -> None:
        """Build/reset episode state after the environment has reset."""

    @abstractmethod
    def act(self, observation: Any) -> PolicyStep:
        """Return the next action. A safe final action should be held on exhaustion."""

    def close(self) -> None:
        """Release policy-side resources."""
