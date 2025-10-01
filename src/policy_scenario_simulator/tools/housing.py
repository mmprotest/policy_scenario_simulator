"""Housing market tool with environment integration."""
from __future__ import annotations

from typing import Any, Dict, Optional

from ..data.models import ToolContext
from ..environment.simulator import EnvironmentSimulator
from .base import EnvironmentTool


class HousingMarketTool(EnvironmentTool):
    """Simulates housing market interactions with concrete outcomes."""

    def __init__(self, environment: EnvironmentSimulator) -> None:
        super().__init__(name="housing_market", environment=environment)

    def invoke(
        self,
        *,
        arguments: Dict[str, Any],
        context: ToolContext,
        actor_id: Optional[str],
    ) -> Any:
        method = arguments.get("method")
        if method == "listings":
            return self._handle_listings(arguments)
        if method == "apply_for_unit":
            if actor_id is None:
                raise ValueError("actor_id required for apply_for_unit")
            return self._handle_application(actor_id, arguments)
        if method == "rent_change_request":
            return self._handle_rent_change(actor_id, arguments)
        raise ValueError(f"Unsupported housing market method: {method}")

    # ------------------------------------------------------------------
    # Method handlers
    # ------------------------------------------------------------------
    def _handle_listings(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        query = arguments.get("query", {})
        max_rent = query.get("max_rent")
        location = query.get("location")
        units = self.environment.list_units(max_rent=max_rent, location=location)
        return {
            "query": query,
            "units": [
                {
                    "unit_id": unit.unit_id,
                    "rent": unit.rent,
                    "location": unit.location,
                    "bedrooms": unit.bedrooms,
                }
                for unit in units
            ],
        }

    def _handle_application(self, actor_id: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        unit_id = arguments.get("unit_id")
        if not unit_id:
            max_rent = arguments.get("max_rent")
            location = arguments.get("location")
            candidates = self.environment.list_units(max_rent=max_rent, location=location)
            if not candidates:
                raise ValueError("No units available within criteria")
            unit_id = candidates[0].unit_id
        application = self.environment.submit_application(actor_id, unit_id)
        return {
            "application_id": application.application_id,
            "status": application.status,
            "wait_time": application.wait_time,
        }

    def _handle_rent_change(self, actor_id: Optional[str], arguments: Dict[str, Any]) -> Dict[str, Any]:
        pct = float(arguments.get("pct", 0.0))
        unit_id = arguments.get("unit_id")
        if unit_id is None:
            raise ValueError("unit_id is required for rent_change_request")
        return self.environment.record_rent_adjustment(actor_id, unit_id, pct)
