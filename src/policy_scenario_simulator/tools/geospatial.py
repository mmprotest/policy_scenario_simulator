"""Geospatial tool deriving information from environment state."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

from ..data.models import ToolContext
from ..environment.simulator import EnvironmentSimulator
from .base import EnvironmentTool


class GeospatialTool(EnvironmentTool):
    """Provides geospatial lookups for services and travel time."""

    def __init__(self, environment: EnvironmentSimulator) -> None:
        super().__init__(name="geospatial", environment=environment)

    def invoke(
        self,
        *,
        arguments: Dict[str, Any],
        context: ToolContext,
        actor_id: Optional[str],
    ) -> Dict[str, Any]:
        method = arguments.get("method")
        if method == "nearest_services":
            return self._nearest_services(arguments)
        if method == "travel_time":
            return self._travel_time(arguments)
        raise ValueError(f"Unsupported geospatial method: {method}")

    def _nearest_services(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        service_type = arguments.get("type", "general")
        k = int(arguments.get("k", 3))
        lat = float(arguments.get("lat", 0.0))
        lon = float(arguments.get("lon", 0.0))
        results = []
        for idx, unit in enumerate(self.environment.state.units.values()):
            pseudo = self._distance(lat, lon, idx)
            results.append({"id": f"{service_type}-{unit.unit_id}", "distance_km": round(pseudo, 2)})
        results.sort(key=lambda item: item["distance_km"])
        return {"type": service_type, "results": results[:k]}

    def _travel_time(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        origin = arguments.get("origin")
        destination = arguments.get("destination")
        if not origin or not destination:
            raise ValueError("origin and destination are required")
        pseudo_distance = abs(hash((origin, destination))) % 80 / 2 + 1
        mode = arguments.get("mode", "transit")
        speed = 25 if mode == "transit" else 40
        minutes = pseudo_distance / speed * 60
        congestion_factor = 1 + len(self.environment.state.applications) / 100
        minutes *= congestion_factor
        return {"minutes": round(minutes, 1)}

    @staticmethod
    def _distance(lat: float, lon: float, seed: int) -> float:
        return abs(math.sin(lat + seed)) + abs(math.cos(lon - seed / 10)) + 0.5
