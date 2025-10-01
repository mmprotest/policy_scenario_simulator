"""Smoke tests for the population synthesizer."""
from policy_scenario_simulator.data.models import PopulationHints
from policy_scenario_simulator.population.synthesizer import PopulationSynthesizer


def test_synthesize_population_deterministic():
    hints = PopulationHints(
        distributions={"tenure": {"rent": 0.7, "own": 0.3}},
        roles={"tenant": 0.65, "landlord": 0.25, "agent": 0.1},
        geo_mix={"SA2-001": 0.6, "SA2-002": 0.4},
    )
    synthesizer = PopulationSynthesizer(hints=hints, seed=42)
    population_a = synthesizer.synthesize(size=4)
    population_b = synthesizer.synthesize(size=4)
    assert population_a == population_b
