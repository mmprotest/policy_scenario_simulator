"""Population synthesizer stub."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List

from ..data.models import AgentProfile, Household, PersonaPreferences, Population, PopulationHints


@dataclass
class PopulationSynthesizer:
    """Generates agents from priors."""

    hints: PopulationHints
    seed: int

    def synthesize(self, size: int) -> Population:
        rng = random.Random(self.seed)
        agents: List[AgentProfile] = []
        households: List[Household] = []
        for i in range(size):
            household_id = f"hh-{i // 2}"
            if i % 2 == 0:
                households.append(
                    Household(
                        id=household_id,
                        size=2,
                        income=60000 + rng.randint(-5000, 5000),
                        tenure=rng.choice(list(self.hints.distributions.get("tenure", {}).keys()) or ["rent"]),
                        location=rng.choice(list(self.hints.geo_mix.keys()) or ["SA2-000"]),
                    )
                )
            agents.append(
                AgentProfile(
                    id=f"agent-{i}",
                    household_id=household_id,
                    role=rng.choices(list(self.hints.roles.keys()), weights=self.hints.roles.values())[0],
                    traits={"risk_aversion": rng.random()},
                    skills={"negotiation": rng.random()},
                    budgets={"monthly": rng.randint(1500, 2500)},
                    compliance=rng.random(),
                    preferences=PersonaPreferences(),
                )
            )
        return Population(agents=agents, households=households)
