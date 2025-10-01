"""Storage connector stubs for event logs and vector memories."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Mapping

from ..data.models import Action, Observation


@dataclass
class EventLogConnector:
    """Persists actions and observations in a columnar-friendly layout."""

    root_path: Path

    def write_actions(self, run_id: str, actions: Iterable[Action]) -> None:
        self.root_path.mkdir(parents=True, exist_ok=True)
        path = self.root_path / f"{run_id}_actions.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            for action in actions:
                handle.write(action.model_dump_json())
                handle.write("\n")

    def write_observations(self, run_id: str, observations: Iterable[Observation]) -> None:
        self.root_path.mkdir(parents=True, exist_ok=True)
        path = self.root_path / f"{run_id}_observations.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            for observation in observations:
                handle.write(observation.model_dump_json())
                handle.write("\n")


@dataclass
class VectorStoreConnector:
    """Stub connector for vector memories."""

    root_path: Path

    def upsert(self, run_id: str, embeddings: Mapping[str, List[float]]) -> None:
        self.root_path.mkdir(parents=True, exist_ok=True)
        path = self.root_path / f"{run_id}_vectors.json"
        data = {key: value for key, value in embeddings.items()}
        path.write_text(str(data))
