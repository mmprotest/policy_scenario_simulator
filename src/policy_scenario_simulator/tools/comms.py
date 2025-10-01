"""Communication tool integrated with the environment messaging system."""
from __future__ import annotations

from typing import Any, Dict, Optional

from ..data.models import ToolContext
from ..environment.simulator import EnvironmentSimulator
from .base import EnvironmentTool


class CommsTool(EnvironmentTool):
    """Simulates messaging between agents and parties."""

    def __init__(self, environment: EnvironmentSimulator) -> None:
        super().__init__(name="comms", environment=environment)

    def invoke(
        self,
        *,
        arguments: Dict[str, Any],
        context: ToolContext,
        actor_id: Optional[str],
    ) -> Dict[str, Any]:
        method = arguments.get("method")
        if method == "send_letter":
            return self._send_letter(arguments)
        if method == "receive_notice":
            return self._receive_notice(arguments, actor_id)
        raise ValueError(f"Unsupported comms method: {method}")

    def _send_letter(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        recipient = arguments.get("to_party")
        if not recipient:
            raise ValueError("to_party is required")
        receipt_id = self.environment.send_message(
            recipient,
            {
                "from": arguments.get("from_agent"),
                "template_id": arguments.get("template_id"),
                "params": arguments.get("params", {}),
            },
        )
        return {"receipt_id": receipt_id}

    def _receive_notice(self, arguments: Dict[str, Any], actor_id: Optional[str]) -> Dict[str, Any]:
        target = arguments.get("agent_id") or actor_id
        if not target:
            raise ValueError("agent_id is required")
        messages = self.environment.receive_messages(target)
        return {"messages": messages}
