"""Deterministic environment simulator for rental policy scenarios."""
from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Protocol, Tuple

from ..data.models import Observation

logger = logging.getLogger(__name__)


@dataclass
class HousingUnit:
    """Represents a residential unit in the simulation."""

    unit_id: str
    location: str
    rent: float
    bedrooms: int
    landlord_id: Optional[str]
    occupants: List[str] = field(default_factory=list)
    rent_history: List[Tuple[int, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.rent_history:
            self.rent_history.append((0, self.rent))

    @property
    def vacancy(self) -> bool:
        return len(self.occupants) < self.bedrooms


@dataclass
class HousingApplication:
    """Tracks a tenant application for a housing unit."""

    application_id: str
    agent_id: str
    unit_id: str
    submitted_tick: int
    wait_time: int
    status: str = "pending"
    decision_tick: Optional[int] = None

    def approve(self, tick: int) -> None:
        self.status = "approved"
        self.decision_tick = tick

    def reject(self, tick: int) -> None:
        self.status = "rejected"
        self.decision_tick = tick


@dataclass
class AdminCase:
    """Simple representation of a filed administrative case."""

    case_id: str
    agent_id: str
    case_type: str
    details: Dict[str, Any]
    stage: str = "filed"
    next_actions: List[str] = field(default_factory=list)

    def advance(self, stage: str, next_actions: Optional[List[str]] = None) -> None:
        self.stage = stage
        if next_actions is not None:
            self.next_actions = next_actions


@dataclass
class TenantStatus:
    """Holds state about a tenant within the environment."""

    agent_id: str
    household_income: float
    monthly_income: float
    unit_id: Optional[str]
    rent: float
    arrears: float = 0.0
    eviction_notices: int = 0
    last_message_tick: Optional[int] = None

    @property
    def rent_burden(self) -> float:
        if self.monthly_income == 0:
            return 1.0
        return self.rent / self.monthly_income


@dataclass
class EnvironmentState:
    """Container for world state managed by the simulator."""

    tick: int
    units: Dict[str, HousingUnit]
    tenant_status: Dict[str, TenantStatus]
    applications: Dict[str, HousingApplication] = field(default_factory=dict)
    messages: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    admin_cases: Dict[str, AdminCase] = field(default_factory=dict)
    price_index: List[float] = field(default_factory=lambda: [100.0])
    metrics: Dict[str, Any] = field(
        default_factory=lambda: {
            "evictions": 0,
            "applications_submitted": 0,
            "applications_approved": 0,
            "cases_filed": 0,
            "rent_adjustments": 0,
            "rent_increase_rejections": 0,
        }
    )


class Shock(Protocol):
    """Protocol for exogenous shocks."""

    def apply(self, state: EnvironmentState) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class EnvironmentSimulator:
    """Steps the environment forward in time with deterministic outcomes."""

    def __init__(
        self,
        *,
        population,
        lever_values: Dict[str, float],
        seed: int,
        shocks: Optional[Iterable[Shock]] = None,
    ) -> None:
        from ..data.models import Population  # local import to avoid cycle

        if not isinstance(population, Population):
            raise TypeError("population must be a policy_scenario_simulator Population instance")
        self._rng = random.Random(seed)
        self.lever_values = lever_values
        self.shocks: List[Shock] = list(shocks or [])
        units, tenant_status = self._initialise_state(population)
        self.state = EnvironmentState(tick=0, units=units, tenant_status=tenant_status)

    # ------------------------------------------------------------------
    # Observation helpers
    # ------------------------------------------------------------------
    def observe(self, agent_id: str) -> Observation:
        """Return an observation capturing relevant local signals for an agent."""

        tenant = self.state.tenant_status.get(agent_id)
        signals: Dict[str, Any] = {}
        if tenant:
            signals.update(
                {
                    "rent": tenant.rent,
                    "rent_burden": round(tenant.rent_burden, 3),
                    "arrears": tenant.arrears,
                    "eviction_notices": tenant.eviction_notices,
                    "price_index": self.state.price_index[-1],
                    "available_units_summary": self._available_units_summary(),
                }
            )
        else:
            signals["price_index"] = self.state.price_index[-1]

        messages = self.state.messages.get(agent_id, [])
        return Observation(
            agent_id=agent_id,
            tick=self.state.tick,
            env_state_delta={"units": len(self.state.units)},
            signals=signals,
            messages=list(messages),
        )

    def _available_units_summary(self) -> Dict[str, Any]:
        vacant_rents = [unit.rent for unit in self.state.units.values() if unit.vacancy]
        if not vacant_rents:
            return {"vacant": 0, "min": None, "median": None}
        return {
            "vacant": len(vacant_rents),
            "min": min(vacant_rents),
            "median": median(vacant_rents),
        }

    # ------------------------------------------------------------------
    # Tenant and housing operations used by tools
    # ------------------------------------------------------------------
    def list_units(self, *, max_rent: Optional[float] = None, location: Optional[str] = None) -> List[HousingUnit]:
        units = [unit for unit in self.state.units.values() if unit.vacancy]
        if max_rent is not None:
            units = [unit for unit in units if unit.rent <= max_rent]
        if location is not None:
            units = [unit for unit in units if unit.location == location]
        units.sort(key=lambda unit: unit.rent)
        return units

    def submit_application(self, agent_id: str, unit_id: str) -> HousingApplication:
        if unit_id not in self.state.units:
            raise ValueError(f"Unknown unit {unit_id}")
        unit = self.state.units[unit_id]
        application_id = f"app-{len(self.state.applications) + 1}"
        wait_time = 1 + len([app for app in self.state.applications.values() if app.unit_id == unit_id and app.status == "pending"])
        application = HousingApplication(
            application_id=application_id,
            agent_id=agent_id,
            unit_id=unit_id,
            submitted_tick=self.state.tick,
            wait_time=wait_time,
        )
        self.state.applications[application_id] = application
        self.state.metrics["applications_submitted"] += 1
        logger.debug("Application %s submitted for unit %s", application_id, unit_id)
        return application

    def approve_application(self, application: HousingApplication) -> None:
        unit = self.state.units[application.unit_id]
        tenant = self.state.tenant_status.get(application.agent_id)
        if tenant is None:
            return
        if not unit.vacancy and tenant.unit_id != unit.unit_id:
            application.reject(self.state.tick)
            return
        if tenant.unit_id and tenant.unit_id != unit.unit_id:
            self._vacate_unit(tenant)
        if tenant.agent_id not in unit.occupants:
            unit.occupants.append(tenant.agent_id)
        tenant.unit_id = unit.unit_id
        tenant.rent = unit.rent
        tenant.arrears = max(0.0, tenant.arrears - unit.rent * 0.25)
        application.approve(self.state.tick)
        self.state.metrics["applications_approved"] += 1
        logger.info("Application %s approved at tick %s", application.application_id, self.state.tick)

    def _vacate_unit(self, tenant: TenantStatus) -> None:
        if tenant.unit_id and tenant.unit_id in self.state.units:
            unit = self.state.units[tenant.unit_id]
            if tenant.agent_id in unit.occupants:
                unit.occupants.remove(tenant.agent_id)
        tenant.unit_id = None

    def record_rent_adjustment(self, landlord_id: Optional[str], unit_id: str, pct: float) -> Dict[str, Any]:
        if unit_id not in self.state.units:
            raise ValueError(f"Unknown unit {unit_id}")
        unit = self.state.units[unit_id]
        cap_pct = self.lever_values.get("rent_cap_pct", 0.05)
        if pct > cap_pct:
            self.state.metrics["rent_increase_rejections"] += 1
            return {"approved": False, "new_rent": unit.rent, "reason": "exceeds_cap"}
        new_rent = round(unit.rent * (1 + pct), 2)
        unit.rent = new_rent
        unit.rent_history.append((self.state.tick, new_rent))
        for occupant in list(unit.occupants):
            tenant = self.state.tenant_status.get(occupant)
            if tenant:
                tenant.rent = new_rent
        self.state.metrics["rent_adjustments"] += 1
        return {"approved": True, "new_rent": new_rent}

    def send_message(self, recipient_id: str, message: Dict[str, Any]) -> str:
        envelope = {"tick": self.state.tick, **message}
        self.state.messages.setdefault(recipient_id, []).append(envelope)
        tenant = self.state.tenant_status.get(recipient_id)
        if tenant:
            tenant.last_message_tick = self.state.tick
        receipt_id = f"msg-{recipient_id}-{self.state.tick}-{len(self.state.messages[recipient_id])}"
        logger.debug("Message %s sent to %s", receipt_id, recipient_id)
        return receipt_id

    def receive_messages(self, agent_id: str) -> List[Dict[str, Any]]:
        return list(self.state.messages.get(agent_id, []))

    def file_case(self, agent_id: str, case_type: str, details: Dict[str, Any]) -> AdminCase:
        case_id = f"case-{len(self.state.admin_cases) + 1}"
        case = AdminCase(case_id=case_id, agent_id=agent_id, case_type=case_type, details=details)
        self.state.admin_cases[case_id] = case
        self.state.metrics["cases_filed"] += 1
        logger.info("Case %s filed by %s", case_id, agent_id)
        return case

    def advance_cases(self) -> None:
        cap_pct = self.lever_values.get("rent_cap_pct", 0.05)
        inspection_rate = self.lever_values.get("inspection_rate", 0.1)
        for case in self.state.admin_cases.values():
            if case.stage != "filed":
                continue
            rent_increase = case.details.get("rent_increase_pct", 0.0)
            if rent_increase > cap_pct:
                case.advance("resolved", ["refund_overcharge"])
                tenant = self.state.tenant_status.get(case.agent_id)
                if tenant:
                    tenant.arrears = max(0.0, tenant.arrears - tenant.rent * rent_increase)
            elif self._rng.random() < inspection_rate:
                case.advance("investigating", ["await_inspection"])
            else:
                case.advance("closed", [])

    def trigger_eviction(self, agent_id: str) -> None:
        tenant = self.state.tenant_status.get(agent_id)
        if not tenant:
            return
        tenant.eviction_notices += 1
        if tenant.eviction_notices >= 2:
            self._vacate_unit(tenant)
            tenant.arrears = 0.0
            tenant.eviction_notices = 0
            self.state.metrics["evictions"] += 1

    # ------------------------------------------------------------------
    # Tick advancement
    # ------------------------------------------------------------------
    def step(self) -> None:
        """Advance the environment by one tick, resolving queues and shocks."""

        self.state.tick += 1
        logger.debug("Environment advanced to tick %s", self.state.tick)
        self._progress_applications()
        self.advance_cases()
        self._apply_price_drift()
        for shock in self.shocks:
            logger.debug("Applying shock %s", shock)
            shock.apply(self.state)

    def _progress_applications(self) -> None:
        for application in list(self.state.applications.values()):
            if application.status != "pending":
                continue
            if self.state.tick - application.submitted_tick >= application.wait_time:
                self.approve_application(application)

    def _apply_price_drift(self) -> None:
        base = self.state.price_index[-1]
        subsidy = self.lever_values.get("subsidy_per_week", 0.0)
        drift = 0.01 - subsidy / 1000.0
        seasonal = math.sin(self.state.tick / 3) * 0.005
        next_value = round(base * (1 + drift + seasonal), 2)
        self.state.price_index.append(max(50.0, next_value))

    # ------------------------------------------------------------------
    # Summary helpers
    # ------------------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        """Return a snapshot of key outcome indicators."""

        tenants = [tenant for tenant in self.state.tenant_status.values() if tenant.unit_id]
        rent_burdens = [tenant.rent_burden for tenant in tenants]
        wait_times = [
            (application.decision_tick - application.submitted_tick)
            for application in self.state.applications.values()
            if application.status == "approved" and application.decision_tick is not None
        ]
        cases_per_tenant = (
            self.state.metrics["cases_filed"] / max(1, len(self.state.tenant_status))
        )
        return {
            "tenant_count": len(self.state.tenant_status),
            "occupied_units": len(tenants),
            "evictions": self.state.metrics["evictions"],
            "rent_burdens": rent_burdens,
            "wait_times": wait_times,
            "price_index": self.state.price_index[-10:],
            "cases_per_tenant": cases_per_tenant,
            "rent_increase_rejections": self.state.metrics["rent_increase_rejections"],
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _initialise_state(self, population) -> Tuple[Dict[str, HousingUnit], Dict[str, TenantStatus]]:
        from ..data.models import AgentProfile, Household

        households_by_id: Dict[str, Household] = {household.id: household for household in population.households}
        tenant_status: Dict[str, TenantStatus] = {}
        units: Dict[str, HousingUnit] = {}
        landlords = [agent for agent in population.agents if agent.role == "landlord"]
        landlord_cycle = (landlords or [None])
        landlord_index = 0

        def next_landlord() -> Optional[str]:
            nonlocal landlord_index
            if not landlords:
                return None
            landlord = landlords[landlord_index % len(landlords)].id
            landlord_index += 1
            return landlord

        for i, household in enumerate(population.households):
            landlord_id = next_landlord()
            base_rent = max(250.0, household.income / 52 * 0.25)
            rent = round(base_rent * (0.9 + self._rng.random() * 0.2), 2)
            unit = HousingUnit(
                unit_id=f"unit-{i+1}",
                location=household.location,
                rent=rent,
                bedrooms=max(1, household.size // 2 + household.size % 2),
                landlord_id=landlord_id,
            )
            units[unit.unit_id] = unit

        for agent in population.agents:
            if agent.role != "tenant":
                continue
            household = households_by_id.get(agent.household_id or "")
            income = (household.income if household else 60000) / 12
            assigned_unit = self._assign_initial_unit(agent.id, units)
            rent = assigned_unit.rent if assigned_unit else min(units.values(), key=lambda u: u.rent).rent
            tenant_status[agent.id] = TenantStatus(
                agent_id=agent.id,
                household_income=household.income if household else 60000,
                monthly_income=income,
                unit_id=assigned_unit.unit_id if assigned_unit else None,
                rent=rent,
            )
            if assigned_unit:
                assigned_unit.occupants.append(agent.id)

        # Create additional vacant units to allow movement
        for j in range(max(3, len(population.households) // 3)):
            unit_id = f"vacant-{j+1}"
            rent = round(280 + self._rng.random() * 120, 2)
            units[unit_id] = HousingUnit(
                unit_id=unit_id,
                location=self._rng.choice(list({house.location for house in population.households}) or ["SA2-000"]),
                rent=rent,
                bedrooms=2,
                landlord_id=next_landlord(),
            )

        return units, tenant_status

    def _assign_initial_unit(self, agent_id: str, units: Dict[str, HousingUnit]) -> Optional[HousingUnit]:
        vacant_units = [unit for unit in units.values() if unit.vacancy]
        if not vacant_units:
            return None
        chosen = min(vacant_units, key=lambda unit: unit.rent + self._rng.random() * 20)
        logger.debug("Assigning agent %s to unit %s", agent_id, chosen.unit_id)
        return chosen
