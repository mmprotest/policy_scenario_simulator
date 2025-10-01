"""Transport tool estimating deterministic routes and bookings."""
from __future__ import annotations

from typing import Any, Dict, Optional

from ..data.models import ToolContext
from ..environment.simulator import EnvironmentSimulator
from .base import EnvironmentTool


class TransportTool(EnvironmentTool):
    """Provides routing and booking services with reproducible estimates."""

    def __init__(self, environment: EnvironmentSimulator) -> None:
        super().__init__(name="transport", environment=environment)
        self._routes: Dict[str, Dict[str, float]] = {}

    def invoke(
        self,
        *,
        arguments: Dict[str, Any],
        context: ToolContext,
        actor_id: Optional[str],
    ) -> Dict[str, float]:
        method = arguments.get("method")
        if method == "route_plan":
            return self._route_plan(arguments)
        if method == "book_trip":
            return self._book_trip(arguments)
        raise ValueError(f"Unsupported transport method: {method}")

    def _route_plan(self, arguments: Dict[str, Any]) -> Dict[str, float]:
        origin = arguments.get("origin")
        destination = arguments.get("destination")
        if not origin or not destination:
            raise ValueError("origin and destination are required")
        pseudo_distance = self._distance(origin, destination)
        base_speed = 35  # km/h
        congestion = 1 + self.environment.lever_values.get("incident_response_time", 0.0) / 60
        duration = pseudo_distance / base_speed * 60 * congestion
        route_ref = f"route-{abs(hash((origin, destination))) % 10_000}"
        self._routes[route_ref] = {"eta": duration, "cost": max(3.0, pseudo_distance * 0.2)}
        return {"route_ref": route_ref, "eta": round(duration, 1), "distance_km": round(pseudo_distance, 2)}

    def _book_trip(self, arguments: Dict[str, Any]) -> Dict[str, float]:
        route_ref = arguments.get("route_ref")
        if not route_ref or route_ref not in self._routes:
            raise ValueError("Unknown route_ref; call route_plan first")
        info = self._routes[route_ref]
        return {"eta": round(info["eta"], 1), "cost": round(info["cost"], 2)}

    @staticmethod
    def _distance(origin: str, destination: str) -> float:
        """Derive a reproducible pseudo-distance based on the identifiers."""

        seed = abs(hash((origin, destination))) % 1000
        return 2.0 + (seed / 100.0)
