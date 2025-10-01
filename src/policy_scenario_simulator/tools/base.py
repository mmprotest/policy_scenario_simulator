"""Tool base classes and validation helpers."""
from __future__ import annotations

import abc
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from ..data.models import BaseModel, ToolContext, ToolResult, ToolTelemetry


@dataclass
class ToolContract(BaseModel):
    """Schema for validating tool arguments."""

    context: ToolContext
    arguments: Dict[str, Any]


class BaseTool(abc.ABC):
    """Abstract base class for all tools."""

    name: str

    def __init__(self, name: str) -> None:
        self.name = name

    def execute(self, *, arguments: Dict[str, Any], context: ToolContext, actor_id: Optional[str]) -> ToolResult:
        """Validate input and invoke the concrete tool implementation."""

        start = time.perf_counter()
        ToolContract(context=context, arguments=dict(arguments))
        try:
            data = self.invoke(arguments=arguments, context=context, actor_id=actor_id)
            error = None
        except Exception as exc:  # pragma: no cover - defensive
            data = {"error": str(exc)}
            error = str(exc)
        latency_ms = (time.perf_counter() - start) * 1000
        return ToolResult(data=data, telemetry=ToolTelemetry(latency_ms=latency_ms, error=error))

    @abc.abstractmethod
    def invoke(self, *, arguments: Dict[str, Any], context: ToolContext, actor_id: Optional[str]) -> Any:
        """Execute the tool logic and return structured data."""


class ReadOnlyTool(BaseTool):
    """Base class for read-only tools."""

    def invoke(self, *, arguments: Dict[str, Any], context: ToolContext, actor_id: Optional[str]) -> Any:
        return self._read(arguments=arguments, context=context, actor_id=actor_id)

    @abc.abstractmethod
    def _read(self, *, arguments: Dict[str, Any], context: ToolContext, actor_id: Optional[str]) -> Any:
        raise NotImplementedError


class EnvironmentTool(BaseTool):
    """Base class for tools that need to mutate the environment state."""

    def __init__(self, name: str, environment) -> None:
        super().__init__(name=name)
        self.environment = environment
