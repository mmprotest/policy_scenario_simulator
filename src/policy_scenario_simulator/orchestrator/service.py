"""Scenario orchestrator service with executable simulation loop."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from ..agents.runtime import AgentCluster, AgentRuntimeConfig
from ..data.models import (
    Action,
    EpisodeRunRecord,
    MetricBundle,
    Observation,
    Population,
    RunManifest,
    Scenario,
)
from ..environment.simulator import EnvironmentSimulator
from ..storage.connectors import EventLogConnector, VectorStoreConnector
from ..tools.admin import AdminTool
from ..tools.comms import CommsTool
from ..tools.economy import EconomyTool
from ..tools.geospatial import GeospatialTool
from ..tools.housing import HousingMarketTool
from ..tools.legal import LegalLookupTool
from ..tools.transport import TransportTool

logger = logging.getLogger(__name__)


@dataclass
class SimulationTick:
    """Value object capturing the current tick number and timestamp."""

    tick_id: int
    timestamp: datetime


@dataclass
class ScenarioOrchestrator:
    """Coordinates population, agents, environment, and evaluation."""

    scenario: Scenario
    population: Population
    output_dir: Path
    evaluator: "MetricsEvaluator"
    event_log: EventLogConnector
    vector_store: VectorStoreConnector
    seed: int
    _current_tick: Optional[SimulationTick] = None
    _run_record: Optional[EpisodeRunRecord] = None
    _environment: Optional[EnvironmentSimulator] = None
    _agent_runtime: Optional[AgentCluster] = None
    _latest_summary: Optional[Dict[str, object]] = None

    # ------------------------------------------------------------------
    def run(self, lever_values: Dict[str, float]) -> EpisodeRunRecord:
        """Execute a full simulation run for the supplied lever configuration."""

        run_record = self.start_run(lever_values)
        environment, runtime = self._initialise_runtime(lever_values)
        actions: List[Action] = []
        observations: List[Observation] = []
        agent_ids = [agent.id for agent in self.population.agents]
        for _ in range(self.scenario.ticks):
            tick_observations = [environment.observe(agent_id) for agent_id in agent_ids]
            observations.extend(tick_observations)
            tick_actions = runtime.step(tick_observations)
            actions.extend(tick_actions)
            self.event_log.write_observations(run_record.run_id, tick_observations)
            self.event_log.write_actions(run_record.run_id, tick_actions)
            environment.step()
            self.advance_tick()
        summary = environment.summary()
        self._latest_summary = summary
        self._persist_embeddings(run_record.run_id, observations)
        metrics = self.evaluator.compute_metrics(
            run_id=run_record.run_id,
            actions=actions,
            observations=observations,
            state_summary=summary,
        )
        completed_record = self.complete_run(metrics)
        return completed_record

    # ------------------------------------------------------------------
    def start_run(self, lever_values: Dict[str, float]) -> EpisodeRunRecord:
        logger.info("Starting run for scenario %s", self.scenario.id)
        run_id = f"{self.scenario.id}-{int(datetime.utcnow().timestamp())}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        now_iso = datetime.utcnow().isoformat()
        self._run_record = EpisodeRunRecord(
            run_id=run_id,
            scenario_id=self.scenario.id,
            start=now_iso,
            end=None,
            seed=self.seed,
            lever_values=lever_values,
            metrics={},
            artifacts_uri=str(self.output_dir.absolute()),
        )
        self._persist_manifest(lever_values, run_id)
        start_time = self._parse_start_time(self.scenario.start_time)
        self._current_tick = SimulationTick(tick_id=0, timestamp=start_time)
        return self._run_record

    def advance_tick(self) -> SimulationTick:
        if self._current_tick is None:
            raise RuntimeError("Run has not been started.")
        next_tick = self._current_tick.tick_id + 1
        logger.debug("Advancing scenario %s to tick %s", self.scenario.id, next_tick)
        self._current_tick = SimulationTick(
            tick_id=next_tick,
            timestamp=self._current_tick.timestamp,
        )
        return self._current_tick

    def complete_run(self, metrics: MetricBundle) -> EpisodeRunRecord:
        if self._run_record is None:
            raise RuntimeError("Run has not been started.")
        logger.info("Completing run %s", self._run_record.run_id)
        metrics_payload = {
            "calibration": metrics.calibration,
            "realism": metrics.realism,
            "outcomes": metrics.outcomes,
            "metadata": metrics.metadata,
        }
        updated_record = self._run_record.copy(
            update={
                "end": datetime.utcnow().isoformat(),
                "metrics": metrics_payload,
            }
        )
        self._run_record = updated_record
        record_path = self.output_dir / f"{self._run_record.run_id}_record.json"
        record_path.write_text(updated_record.model_dump_json(indent=2))
        return updated_record

    # ------------------------------------------------------------------
    def _initialise_runtime(self, lever_values: Dict[str, float]) -> Tuple[EnvironmentSimulator, AgentCluster]:
        environment = EnvironmentSimulator(
            population=self.population,
            lever_values=lever_values,
            seed=self.seed,
        )
        tools = self._build_tools(environment)
        runtime = AgentCluster(
            agent_ids=[agent.id for agent in self.population.agents],
            tools=tools,
            config=AgentRuntimeConfig(seed=self.seed),
            environment=environment,
            scenario_id=self.scenario.id,
            agent_profiles={agent.id: agent for agent in self.population.agents},
            lever_values=lever_values,
        )
        self._environment = environment
        self._agent_runtime = runtime
        return environment, runtime

    def _build_tools(self, environment: EnvironmentSimulator) -> List:
        return [
            HousingMarketTool(environment),
            LegalLookupTool(environment),
            CommsTool(environment),
            EconomyTool(environment),
            TransportTool(environment),
            GeospatialTool(environment),
            AdminTool(environment),
        ]

    def _persist_embeddings(self, run_id: str, observations: Iterable[Observation]) -> None:
        embeddings = {
            obs.agent_id: [float(obs.signals.get("rent_burden", 0.0)), float(obs.signals.get("arrears", 0.0))]
            for obs in observations
            if "rent_burden" in obs.signals
        }
        if embeddings:
            self.vector_store.upsert(run_id, embeddings)

    def latest_summary(self) -> Optional[Dict[str, object]]:
        return self._latest_summary

    def _persist_manifest(self, lever_values: Dict[str, float], run_id: str) -> None:
        tool_contracts = {
            "housing_market": "v1",
            "legal_lookup": "v1",
            "comms": "v1",
            "economy": "v1",
            "transport": "v1",
            "geospatial": "v1",
            "admin": "v1",
        }
        manifest = RunManifest(
            run_id=run_id,
            scenario_id=self.scenario.id,
            seed=self.seed,
            model_versions={},
            prompt_hashes={},
            tool_contracts=tool_contracts,
            lever_values=lever_values,
            population_checksums={},
            dataset_checksums={},
            created_at=datetime.utcnow().isoformat(),
        )
        manifest_path = self.output_dir / f"{run_id}_manifest.json"
        manifest_path.write_text(manifest.model_dump_json(indent=2))

    @staticmethod
    def _parse_start_time(start_time: str) -> datetime:
        try:
            return datetime.fromisoformat(start_time.replace("Z", "+00:00"))
        except ValueError:
            return datetime.utcnow()


class MetricsEvaluator:
    """Protocol for evaluating simulation runs."""

    def compute_metrics(
        self,
        run_id: str,
        *,
        actions: Iterable[Action],
        observations: Iterable[Observation],
        state_summary: Dict[str, object],
    ) -> MetricBundle:  # pragma: no cover - interface
        raise NotImplementedError
