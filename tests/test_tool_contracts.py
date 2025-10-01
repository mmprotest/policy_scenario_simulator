"""Ensure tool contracts validate inputs."""
import pytest

from policy_scenario_simulator.data.models import AgentProfile, Household, Population, ToolContext
from policy_scenario_simulator.environment.simulator import EnvironmentSimulator
from policy_scenario_simulator.tools.economy import EconomyTool


def test_economy_tool_price_index():
    population = Population(
        agents=[AgentProfile(id="agent-1", household_id="hh-1", role="tenant")],
        households=[Household(id="hh-1", size=2, income=60000, tenure="rent", location="SA2-001")],
    )
    environment = EnvironmentSimulator(population=population, lever_values={}, seed=42)
    tool = EconomyTool(environment)
    context = ToolContext(scenario_id="scn", tick=0)
    result = tool.execute(
        arguments={"method": "price_index", "bucket": "housing"},
        context=context,
        actor_id="agent-1",
    )
    assert result.data["bucket"] == "housing"


def test_tool_invalid_method():
    population = Population(
        agents=[AgentProfile(id="agent-1", household_id="hh-1", role="tenant")],
        households=[Household(id="hh-1", size=2, income=60000, tenure="rent", location="SA2-001")],
    )
    environment = EnvironmentSimulator(population=population, lever_values={}, seed=42)
    tool = EconomyTool(environment)
    context = ToolContext(scenario_id="scn", tick=0)
    result = tool.execute(arguments={"method": "unknown"}, context=context, actor_id="agent-1")
    assert "error" in result.data
