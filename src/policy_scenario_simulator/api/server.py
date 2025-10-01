"""FastAPI server exposing management endpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from fastapi import Depends, FastAPI, HTTPException

from ..data.models import EpisodeRunRecord, MetricBundle, Population, RunProfile, Scenario
from ..metrics.service import MetricsService
from ..orchestrator.service import ScenarioOrchestrator
from ..storage.connectors import EventLogConnector, VectorStoreConnector

ARTIFACTS_ROOT = Path("./artifacts")
app = FastAPI(title="Policy Scenario Simulator")


def get_metrics_service() -> MetricsService:
    return MetricsService(calibration_targets={})


def _run_output_dir(run_id: str, scenario_id: str | None = None) -> Path:
    base = ARTIFACTS_ROOT / (scenario_id or run_id.split("-", 1)[0])
    base.mkdir(parents=True, exist_ok=True)
    return base


@app.post("/runs", response_model=EpisodeRunRecord)
def create_run(
    scenario: Scenario,
    population: Population,
    lever_values: Dict[str, float],
    profile: RunProfile,
    metrics_service: MetricsService = Depends(get_metrics_service),
) -> EpisodeRunRecord:
    output_dir = _run_output_dir("", scenario_id=scenario.id)
    orchestrator = ScenarioOrchestrator(
        scenario=scenario,
        population=population,
        output_dir=output_dir,
        evaluator=metrics_service,
        event_log=EventLogConnector(root_path=output_dir),
        vector_store=VectorStoreConnector(root_path=output_dir / "vectors"),
        seed=profile.runtime.get("seed", scenario.seed),
    )
    return orchestrator.run(lever_values)


@app.get("/runs/{run_id}", response_model=EpisodeRunRecord)
def get_run(run_id: str) -> EpisodeRunRecord:
    path = _run_output_dir(run_id) / f"{run_id}_record.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run not found")
    data = path.read_text()
    record = EpisodeRunRecord.model_validate_json(data)
    return record


@app.post("/evaluate", response_model=MetricBundle)
def evaluate(run_id: str) -> MetricBundle:
    path = _run_output_dir(run_id) / f"{run_id}_record.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run not found")
    record = EpisodeRunRecord.model_validate_json(path.read_text())
    metrics = record.metrics
    return MetricBundle(
        run_id=run_id,
        calibration=metrics.get("calibration", {}),
        realism=metrics.get("realism", {}),
        outcomes=metrics.get("outcomes", {}),
        metadata=metrics.get("metadata", {}),
    )
