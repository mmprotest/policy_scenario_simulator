"""Streamlit UI for running policy scenario simulations."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from policy_scenario_simulator.data.models import Population, RunProfile, Scenario
from policy_scenario_simulator.metrics.service import MetricsService
from policy_scenario_simulator.orchestrator.service import ScenarioOrchestrator
from policy_scenario_simulator.storage.connectors import EventLogConnector, VectorStoreConnector

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
ARTIFACTS_DIR = Path("./artifacts/ui")


def _load_json(path: Path) -> Dict:
    return json.loads(path.read_text())


def _load_default_configs() -> Dict[str, Path]:
    configs = {}
    if CONFIG_DIR.exists():
        for config in CONFIG_DIR.glob("*.json"):
            configs[config.stem] = config
    return configs


def _load_entities(scenario_path: Path, population_path: Path, profile_path: Path) -> tuple[Scenario, Population, RunProfile]:
    scenario = Scenario.model_validate_json(scenario_path.read_text())
    population = Population.model_validate_json(population_path.read_text())
    profile = RunProfile.model_validate_json(profile_path.read_text())
    return scenario, population, profile


def _build_orchestrator(scenario: Scenario, population: Population, profile: RunProfile) -> ScenarioOrchestrator:
    output_dir = ARTIFACTS_DIR / scenario.id
    metrics_service = MetricsService(calibration_targets={})
    return ScenarioOrchestrator(
        scenario=scenario,
        population=population,
        output_dir=output_dir,
        evaluator=metrics_service,
        event_log=EventLogConnector(root_path=output_dir),
        vector_store=VectorStoreConnector(root_path=output_dir / "vectors"),
        seed=profile.runtime.get("seed", scenario.seed),
    )


def _render_metrics(record) -> None:
    st.subheader("Metrics")
    calibration = record.metrics.get("calibration", {})
    realism = record.metrics.get("realism", {})
    outcomes = record.metrics.get("outcomes", {})
    metadata = record.metrics.get("metadata", {})
    cols = st.columns(3)
    with cols[0]:
        st.metric("Eviction Rate", f"{outcomes.get('eviction_rate', 0.0):.2%}")
        st.metric("Affordability", f"{outcomes.get('affordability_index', 0.0):.2f}")
    with cols[1]:
        st.metric("Median Wait", f"{outcomes.get('median_wait', 0.0):.1f} ticks")
        st.metric("Tool Success", f"{realism.get('tool_success_rate', 0.0):.0%}")
    with cols[2]:
        st.metric("Rent Burden Mean", f"{calibration.get('rent_burden_mean', 0.0):.2f}")
        st.metric("Actions Logged", metadata.get("actions_logged", 0))

    st.write("### Calibration")
    st.dataframe(pd.DataFrame.from_dict(calibration, orient="index", columns=["value"]))
    st.write("### Realism")
    st.dataframe(pd.DataFrame.from_dict(realism, orient="index", columns=["value"]))
    st.write("### Outcomes")
    st.dataframe(pd.DataFrame.from_dict(outcomes, orient="index", columns=["value"]))

    price_index = metadata.get("price_index", [])
    if price_index:
        st.write("### Price Index Trend")
        st.line_chart(pd.DataFrame({"tick": list(range(len(price_index))), "value": price_index}).set_index("tick"))


def main() -> None:
    st.set_page_config(page_title="Policy Scenario Simulator", layout="wide")
    st.title("Policy Scenario Simulator")
    st.write("Run scenario simulations with lever adjustments and review metrics.")

    default_configs = _load_default_configs()
    scenario_choice = st.selectbox("Scenario Config", sorted(default_configs), index=0 if default_configs else 0)
    population_choice = st.selectbox("Population Config", sorted(default_configs), index=min(1, len(default_configs) - 1) if default_configs else 0)
    profile_choice = st.selectbox("Run Profile", sorted(default_configs), index=min(2, len(default_configs) - 1) if default_configs else 0)

    uploaded_scenario = st.file_uploader("Upload Scenario JSON", type="json", key="scenario")
    uploaded_population = st.file_uploader("Upload Population JSON", type="json", key="population")
    uploaded_profile = st.file_uploader("Upload Profile JSON", type="json", key="profile")

    scenario_path = None
    population_path = None
    profile_path = None

    if uploaded_scenario:
        scenario_path = Path("/tmp/uploaded_scenario.json")
        scenario_path.write_bytes(uploaded_scenario.getvalue())
    elif scenario_choice in default_configs:
        scenario_path = default_configs[scenario_choice]

    if uploaded_population:
        population_path = Path("/tmp/uploaded_population.json")
        population_path.write_bytes(uploaded_population.getvalue())
    elif population_choice in default_configs:
        population_path = default_configs[population_choice]

    if uploaded_profile:
        profile_path = Path("/tmp/uploaded_profile.json")
        profile_path.write_bytes(uploaded_profile.getvalue())
    elif profile_choice in default_configs:
        profile_path = default_configs[profile_choice]

    if not all([scenario_path, population_path, profile_path]):
        st.warning("Provide scenario, population, and run profile configurations to continue.")
        return

    scenario, population, profile = _load_entities(scenario_path, population_path, profile_path)

    st.sidebar.header("Policy Levers")
    lever_inputs: Dict[str, float] = {}
    for lever, values in scenario.levers.items():
        if not values:
            continue
        min_value = float(min(values))
        max_value = float(max(values))
        if len(values) == 1 or max_value == min_value:
            lever_inputs[lever] = st.sidebar.number_input(lever, value=min_value)
        else:
            step = float(max_value - min_value) / max(len(values) - 1, 1)
            lever_inputs[lever] = st.sidebar.slider(
                lever,
                min_value=min_value,
                max_value=max_value,
                value=float(values[0]),
                step=step,
            )

    if st.sidebar.button("Run Simulation"):
        orchestrator = _build_orchestrator(scenario, population, profile)
        record = orchestrator.run(lever_inputs)
        st.success(f"Run {record.run_id} completed")
        _render_metrics(record)
        summary = orchestrator.latest_summary() or {}
        rent_burdens = summary.get("rent_burdens", [])
        if rent_burdens:
            st.write("### Rent Burden Distribution")
            st.bar_chart(pd.DataFrame({"rent_burden": rent_burdens}))
        wait_times = summary.get("wait_times", [])
        if wait_times:
            st.write("### Application Wait Times")
            st.line_chart(pd.DataFrame({"wait_time": wait_times}))
    else:
        st.info("Configure levers and run the simulation to view results.")


+if __name__ == "__main__":
+    main()
+
