"""Metrics service computing simulation evaluation scores."""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from statistics import mean, median
from typing import Dict, Iterable, List

from ..data.models import Action, MetricBundle, Observation

logger = logging.getLogger(__name__)


@dataclass
class MetricsService:
    """Computes evaluation metrics for a simulation run."""

    calibration_targets: Dict[str, Iterable[float]]

    def compute_metrics(
        self,
        run_id: str,
        *,
        actions: Iterable[Action],
        observations: Iterable[Observation],
        state_summary: Dict[str, object],
    ) -> MetricBundle:
        logger.info("Evaluating run %s", run_id)
        action_list = list(actions)
        observation_list = list(observations)
        rent_burdens: List[float] = [float(x) for x in state_summary.get("rent_burdens", [])]
        wait_times: List[float] = [float(x) for x in state_summary.get("wait_times", [])]
        tenant_count = int(state_summary.get("tenant_count", 1))
        evictions = int(state_summary.get("evictions", 0))
        cases_per_tenant = float(state_summary.get("cases_per_tenant", 0.0))

        average_burden = mean(rent_burdens) if rent_burdens else 0.0
        burden_variance = (
            mean([(value - average_burden) ** 2 for value in rent_burdens]) if rent_burdens else 0.0
        )
        calibration = {
            "rent_burden_mean": round(average_burden, 3),
            "rent_burden_variance": round(burden_variance, 4),
        }

        tool_counts = Counter(action.tool_name for action in action_list)
        errors = sum(1 for action in action_list if isinstance(action.result, dict) and action.result.get("error"))
        success_rate = 1.0 - (errors / max(1, len(action_list)))
        realism = {
            "tool_success_rate": round(success_rate, 3),
            "action_diversity": round(len(tool_counts) / max(1, len(action_list)), 3),
        }

        median_wait = median(wait_times) if wait_times else 0.0
        affordability_index = max(0.0, 1 - average_burden / 0.35) if average_burden else 1.0
        outcomes = {
            "eviction_rate": round(evictions / max(1, tenant_count), 3),
            "median_wait": round(median_wait, 2),
            "affordability_index": round(affordability_index, 3),
            "complaints_rate": round(cases_per_tenant, 3),
        }

        metadata = {
            "observations_logged": len(observation_list),
            "actions_logged": len(action_list),
            "price_index": state_summary.get("price_index", []),
        }

        return MetricBundle(
            run_id=run_id,
            calibration=calibration,
            realism=realism,
            outcomes=outcomes,
            metadata=metadata,
        )
