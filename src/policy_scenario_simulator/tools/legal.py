"""Legal lookup tool with policy aware logic."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..data.models import ToolContext
from ..environment.simulator import EnvironmentSimulator
from .base import ReadOnlyTool


class LegalLookupTool(ReadOnlyTool):
    """Provides legal lookup capabilities tied to scenario policies."""

    def __init__(self, environment: EnvironmentSimulator) -> None:
        super().__init__(name="legal_lookup")
        self.environment = environment

    def _read(
        self,
        *,
        arguments: Dict[str, Any],
        context: ToolContext,
        actor_id: Optional[str],
    ) -> Dict[str, Any]:
        method = arguments.get("method")
        if method == "find_statutes":
            return self._find_statutes(arguments)
        if method == "eligibility_check":
            return self._eligibility_check(arguments, actor_id)
        raise ValueError(f"Unsupported legal lookup method: {method}")

    def _find_statutes(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        topic = (arguments.get("topic") or "").lower()
        jurisdiction = arguments.get("jurisdiction", "VIC")
        statutes = {
            "rent caps": [
                {
                    "ref": "VIC-RTA-120",
                    "summary": "Rent increases capped to policy lever percentage",
                }
            ],
            "eviction": [
                {"ref": "VIC-RTA-330", "summary": "Eviction requires notice and arrears justification"}
            ],
        }
        matches = statutes.get(topic, [])
        return {
            "topic": topic,
            "jurisdiction": jurisdiction,
            "doc_refs": matches,
        }

    def _eligibility_check(self, arguments: Dict[str, Any], actor_id: Optional[str]) -> Dict[str, Any]:
        facts = arguments.get("case_facts", {})
        rent_increase = float(facts.get("rent_increase_pct", 0.0))
        rent_cap = self.environment.lever_values.get("rent_cap_pct", 0.05)
        arrears = float(facts.get("arrears", 0.0))
        eligible = rent_increase > rent_cap or arrears <= 1
        reasons: List[str] = []
        if rent_increase > rent_cap:
            reasons.append("Increase exceeds cap")
        if arrears <= 1:
            reasons.append("Arrears within tolerance")
        if not reasons:
            reasons.append("Criteria not met")
        return {"eligible": eligible, "reasons": reasons, "rent_cap_pct": rent_cap}
