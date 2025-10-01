"""Economy tool exposing deterministic indicators."""
from __future__ import annotations

from typing import Any, Dict, Optional

from ..data.models import ToolContext
from ..environment.simulator import EnvironmentSimulator
from .base import EnvironmentTool


class EconomyTool(EnvironmentTool):
    """Provides economic indicators to agents based on environment data."""

    def __init__(self, environment: EnvironmentSimulator) -> None:
        super().__init__(name="economy", environment=environment)

    def invoke(
        self,
        *,
        arguments: Dict[str, Any],
        context: ToolContext,
        actor_id: Optional[str],
    ) -> Dict[str, Any]:
        method = arguments.get("method")
        if method == "price_index":
            bucket = arguments.get("bucket", "general")
            return {"bucket": bucket, "value": self.environment.state.price_index[-1]}
        if method == "income_event":
            amount = self._income_event(actor_id)
            return {"amount": amount}
        raise ValueError(f"Unsupported economy method: {method}")

    def _income_event(self, actor_id: Optional[str]) -> float:
        if actor_id and actor_id in self.environment.state.tenant_status:
            tenant = self.environment.state.tenant_status[actor_id]
            return round(max(0.0, tenant.monthly_income / 4), 2)
        return 0.0
