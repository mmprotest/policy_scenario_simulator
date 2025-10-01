"""Agent runtime implementing a deterministic plan-act-reflect loop."""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional

from ..data.models import Action, AgentProfile, Observation, ToolContext
from ..environment.simulator import EnvironmentSimulator
from ..tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


@dataclass
class AgentRuntimeConfig:
    """Configuration for the runtime."""

    temperature: float = 0.2
    top_p: float = 0.9
    seed: int = 0
    batch_size: int = 32


@dataclass
class AgentCluster:
    """Represents a batch of agents sharing runtime."""

    agent_ids: List[str]
    tools: Iterable[BaseTool]
    config: AgentRuntimeConfig
    environment: EnvironmentSimulator
    scenario_id: str
    agent_profiles: Mapping[str, AgentProfile]
    lever_values: Mapping[str, float]
    _rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.config.seed)
        self._tools: Dict[str, BaseTool] = {tool.name: tool for tool in self.tools}

    # ------------------------------------------------------------------
    def step(self, observations: List[Observation]) -> List[Action]:
        """Process observations and return actions."""

        logger.debug("Processing %d observations", len(observations))
        actions: List[Action] = []
        for observation in observations:
            plan = self._plan(observation)
            action = self._execute_plan(observation, plan)
            actions.append(action)
        return actions

    # ------------------------------------------------------------------
    def _plan(self, observation: Observation) -> Optional[Dict[str, object]]:
        profile = self.agent_profiles.get(observation.agent_id)
        if not profile:
            return None
        if profile.role == "tenant":
            return self._plan_for_tenant(observation)
        if profile.role == "landlord":
            return self._plan_for_landlord(observation, profile)
        if profile.role == "planner":
            return self._plan_for_planner(observation)
        return None

    def _plan_for_tenant(self, observation: Observation) -> Optional[Dict[str, object]]:
        tenant = self.environment.state.tenant_status.get(observation.agent_id)
        if tenant is None:
            return None
        rent_burden = observation.signals.get("rent_burden", tenant.rent_burden)
        eviction_notices = observation.signals.get("eviction_notices", tenant.eviction_notices)
        available = observation.signals.get("available_units_summary", {"vacant": 0})
        if eviction_notices > 0:
            return {
                "tool_name": "admin",
                "arguments": {
                    "method": "file_case",
                    "case_type": "eviction_dispute",
                    "details": {
                        "rent_increase_pct": 0.0,
                        "arrears": tenant.arrears,
                    },
                },
            }
        if rent_burden > 0.35 and available.get("vacant", 0) > 0:
            max_affordable = tenant.monthly_income * 0.3
            return {
                "tool_name": "housing_market",
                "arguments": {
                    "method": "apply_for_unit",
                    "max_rent": round(max_affordable, 2),
                },
            }
        if observation.messages:
            return {
                "tool_name": "comms",
                "arguments": {"method": "receive_notice"},
            }
        if self._rng.random() < 0.2:
            return {
                "tool_name": "economy",
                "arguments": {"method": "income_event"},
            }
        return None

    def _plan_for_landlord(self, observation: Observation, profile: AgentProfile) -> Optional[Dict[str, object]]:
        units = [unit for unit in self.environment.state.units.values() if unit.landlord_id == profile.id]
        if not units:
            return None
        target = self._rng.choice(units)
        if self.environment.state.tick % 4 == 0:
            pct = min(self.lever_values.get("rent_cap_pct", 0.05) - 0.01, 0.04)
            pct = max(pct, 0.0)
            return {
                "tool_name": "housing_market",
                "arguments": {"method": "rent_change_request", "unit_id": target.unit_id, "pct": pct},
            }
        return None

    def _plan_for_planner(self, observation: Observation) -> Optional[Dict[str, object]]:
        if self.environment.state.tick % max(1, int(1 / max(self.lever_values.get("inspection_rate", 0.1), 0.01))) == 0:
            return {
                "tool_name": "comms",
                "arguments": {
                    "method": "send_letter",
                    "to_party": observation.agent_id,
                    "from_agent": "planner",
                    "template_id": "inspection_notice",
                    "params": {"tick": observation.tick},
                },
            }
        return None

    # ------------------------------------------------------------------
    def _execute_plan(self, observation: Observation, plan: Optional[Dict[str, object]]) -> Action:
        if not plan:
            return self._noop_action(observation)
        tool_name = plan["tool_name"]  # type: ignore[index]
        arguments = plan.get("arguments", {})  # type: ignore[assignment]
        tool = self._tools.get(tool_name)
        context = ToolContext(
            scenario_id=self.scenario_id,
            tick=observation.tick,
            permissions=[],
            actor_id=observation.agent_id,
        )
        if tool is None:
            logger.warning("Tool %s not registered; issuing noop", tool_name)
            return self._noop_action(observation, reason="missing_tool")
        result = tool.execute(arguments=arguments, context=context, actor_id=observation.agent_id)
        return Action(
            actor_id=observation.agent_id,
            tool_name=tool_name,
            arguments=arguments,
            cost=self._estimate_cost(tool_name, result),
            latency=result.telemetry.latency_ms,
            result=result.data,
            reward_tag=None,
        )

    def _noop_action(self, observation: Observation, reason: str = "stable") -> Action:
        return Action(
            actor_id=observation.agent_id,
            tool_name="noop",
            arguments={"reason": reason},
            cost=0.0,
            latency=0.0,
            result={"status": "noop"},
            reward_tag=None,
        )

    def _estimate_cost(self, tool_name: str, result: ToolResult) -> float:
        base_cost = {"housing_market": 2.5, "admin": 5.0, "comms": 1.0, "economy": 0.2, "transport": 0.3}.get(tool_name, 0.1)
        latency_weight = min(result.telemetry.latency_ms / 1000, 1.0)
        return round(base_cost * (1 + latency_weight), 2)
