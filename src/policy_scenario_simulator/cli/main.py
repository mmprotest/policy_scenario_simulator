"""Command line interface for the simulator."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from ..data.models import MetricBundle, Population, RunProfile, Scenario
from ..metrics.service import MetricsService
from ..orchestrator.service import ScenarioOrchestrator
from ..storage.connectors import EventLogConnector, VectorStoreConnector

app = typer.Typer(help="Policy scenario simulator CLI")


@app.command()
def launch_run(
    scenario_path: Path,
    population_path: Path,
    lever_values_path: Path,
    profile_path: Path,
    output_dir: Path = Path("./artifacts"),
) -> None:
    """Launch a simulation run from JSON configs."""

    scenario = Scenario.model_validate_json(scenario_path.read_text())
    population = Population.model_validate_json(population_path.read_text())
    lever_values = json.loads(lever_values_path.read_text())
    profile = RunProfile.model_validate_json(profile_path.read_text())
    metrics_service = MetricsService(calibration_targets={})
    event_log = EventLogConnector(root_path=output_dir)
    vector_store = VectorStoreConnector(root_path=output_dir / "vectors")
    orchestrator = ScenarioOrchestrator(
        scenario=scenario,
        population=population,
        output_dir=output_dir,
        evaluator=metrics_service,
        event_log=event_log,
        vector_store=vector_store,
        seed=profile.runtime.get("seed", scenario.seed),
    )
    completed = orchestrator.run(lever_values)
    typer.echo(f"Run {completed.run_id} completed")
    typer.echo(json.dumps(completed.metrics, indent=2))


@app.command()
def inspect_run(run_id: str, artifacts_dir: Path = Path("./artifacts")) -> None:
    """Inspect stored run manifest."""

    manifest_path = artifacts_dir / f"{run_id}_record.json"
    if not manifest_path.exists():
        raise typer.BadParameter(f"Manifest not found for run {run_id}")
    typer.echo(manifest_path.read_text())


def main() -> None:  # pragma: no cover - CLI entry point
    app()


if __name__ == "__main__":  # pragma: no cover - CLI script
    main()
