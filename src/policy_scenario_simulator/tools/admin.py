"""Administrative tool integrated with environment case management."""
from __future__ import annotations

from typing import Dict, Optional

from ..data.models import ToolContext
from ..environment.simulator import EnvironmentSimulator
from .base import EnvironmentTool


class AdminTool(EnvironmentTool):
    """Simulates administrative case workflows."""

    def __init__(self, environment: EnvironmentSimulator) -> None:
        super().__init__(name="admin", environment=environment)

    def invoke(
        self,
        *,
        arguments: Dict[str, Any],
        context: ToolContext,
        actor_id: Optional[str],
    ) -> Dict[str, Any]:
        method = arguments.get("method")
        if method == "file_case":
            return self._file_case(arguments, actor_id)
        if method == "case_status":
            return self._case_status(arguments)
        raise ValueError(f"Unsupported admin method: {method}")

    def _file_case(self, arguments: Dict[str, Any], actor_id: Optional[str]) -> Dict[str, Any]:
        agent_id = arguments.get("agent_id") or actor_id
        if not agent_id:
            raise ValueError("agent_id is required to file a case")
        case = self.environment.file_case(
            agent_id,
            arguments.get("case_type", "unknown"),
            arguments.get("details", {}),
        )
        return {"case_id": case.case_id, "stage": case.stage}

    def _case_status(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        case_id = arguments.get("case_id")
        if not case_id:
            raise ValueError("case_id is required")
        case = self.environment.state.admin_cases.get(case_id)
        if not case:
            return {"stage": "unknown", "next_actions": []}
        return {"stage": case.stage, "next_actions": case.next_actions}
