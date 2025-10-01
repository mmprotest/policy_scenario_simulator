"""Core data models for the policy scenario simulator."""
from __future__ import annotations

import json
import os
from dataclasses import MISSING, dataclass, field, fields, is_dataclass, asdict, replace
from enum import Enum
from types import UnionType
from collections.abc import Mapping as MappingABC, Sequence as SequenceABC
from typing import Any, Dict, List, Mapping, Optional, Sequence, Type, TypeVar, Union, get_args, get_origin, get_type_hints

T = TypeVar("T", bound="BaseModel")


@dataclass
class BaseModel:
    """Lightweight replacement for pydantic.BaseModel with JSON helpers."""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def model_dump_json(self, *, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def copy(self, update: Optional[Dict[str, Any]] = None) -> "BaseModel":
        return replace(self, **(update or {}))

    @classmethod
    def model_validate_json(cls: Type[T], data: str) -> T:
        payload = json.loads(data)
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls: Type[T], payload: Mapping[str, Any]) -> T:
        values: Dict[str, Any] = {}
        type_hints = get_type_hints(cls)
        for field_info in fields(cls):
            if not field_info.init:
                continue
            key = field_info.name
            annotation = type_hints.get(key, field_info.type)
            if key not in payload:
                if field_info.default is not MISSING:
                    values[key] = field_info.default
                elif field_info.default_factory is not MISSING:  # type: ignore[attr-defined]
                    values[key] = field_info.default_factory()  # type: ignore[misc]
                else:
                    raise ValueError(f"Missing required field {key} for {cls.__name__}")
                continue
            values[key] = cls._coerce(annotation, payload[key])
        return cls(**values)

    @staticmethod
    def _coerce(annotation: Any, value: Any) -> Any:
        if value is None:
            return None
        origin = get_origin(annotation)
        if (
            origin
            and isinstance(origin, type)
            and issubclass(origin, SequenceABC)
            and not issubclass(origin, (str, bytes, bytearray))
        ):
            (item_type,) = get_args(annotation) or (Any,)
            return [BaseModel._coerce(item_type, item) for item in value]
        if origin and isinstance(origin, type) and issubclass(origin, MappingABC):
            args = get_args(annotation)
            value_type = args[1] if len(args) > 1 else Any
            return {key: BaseModel._coerce(value_type, item) for key, item in value.items()}
        if origin in {Union, UnionType}:
            inner_types = [arg for arg in get_args(annotation) if arg is not type(None)]  # noqa: E721
            target = inner_types[0] if inner_types else Any
            return BaseModel._coerce(target, value)
        if isinstance(annotation, type):
            if issubclass(annotation, Enum):
                return annotation(value)
            if is_dataclass(annotation):
                if issubclass(annotation, BaseModel):
                    return annotation.from_dict(value)
                return annotation(**value)
        return value


class Role(str, Enum):
    ADMIN = "admin"
    SCENARIO_AUTHOR = "scenario_author"
    ANALYST = "analyst"
    VIEWER = "viewer"
    TENANT = "tenant"
    LANDLORD = "landlord"
    AGENT = "agent"
    PLANNER = "planner"


@dataclass
class Scenario(BaseModel):
    id: str
    title: str
    description: str
    start_time: str
    ticks: int
    geos: List[str] = field(default_factory=list)
    levers: Mapping[str, Sequence[float]] = field(default_factory=dict)
    constraints: Mapping[str, float] = field(default_factory=dict)
    seed: int = 0


@dataclass
class PersonaPreferences(BaseModel):
    risk_tolerance: float = 0.5
    time_aversion: float = 0.5
    social_influence_weight: float = 0.5


@dataclass
class AgentProfile(BaseModel):
    id: str
    household_id: Optional[str]
    role: str
    traits: Mapping[str, Any] = field(default_factory=dict)
    skills: Mapping[str, float] = field(default_factory=dict)
    budgets: Mapping[str, float] = field(default_factory=dict)
    compliance: float = 0.5
    preferences: PersonaPreferences = field(default_factory=PersonaPreferences)


@dataclass
class Household(BaseModel):
    id: str
    size: int
    income: float
    tenure: str
    location: str


@dataclass
class Population(BaseModel):
    agents: List[AgentProfile]
    households: List[Household]


@dataclass
class AgentState(BaseModel):
    agent_id: str
    tick: int
    beliefs: Mapping[str, Any] = field(default_factory=dict)
    goals: Sequence[str] = field(default_factory=list)
    inventory: Mapping[str, float] = field(default_factory=dict)
    location: str = ""
    fatigue: float = 0.0
    stress: float = 0.0
    memory_refs: Sequence[str] = field(default_factory=list)


@dataclass
class Observation(BaseModel):
    agent_id: str
    tick: int
    env_state_delta: Mapping[str, Any] = field(default_factory=dict)
    signals: Mapping[str, Any] = field(default_factory=dict)
    messages: Sequence[Mapping[str, Any]] = field(default_factory=list)


@dataclass
class Action(BaseModel):
    actor_id: str
    tool_name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    cost: float = 0.0
    latency: float = 0.0
    result: Mapping[str, Any] = field(default_factory=dict)
    reward_tag: Optional[str] = None


@dataclass
class EpisodeRunRecord(BaseModel):
    run_id: str
    scenario_id: str
    start: str
    end: Optional[str]
    seed: int
    lever_values: Mapping[str, Any]
    metrics: Mapping[str, Any] = field(default_factory=dict)
    artifacts_uri: Optional[str] = None


@dataclass
class ToolContext(BaseModel):
    scenario_id: str
    tick: int
    permissions: Sequence[str] = field(default_factory=list)
    actor_id: Optional[str] = None


@dataclass
class ToolTelemetry(BaseModel):
    latency_ms: float
    error: Optional[str] = None


@dataclass
class ToolResult(BaseModel):
    data: Any
    telemetry: ToolTelemetry


@dataclass
class MetricBundle(BaseModel):
    run_id: str
    calibration: Mapping[str, float]
    realism: Mapping[str, float]
    outcomes: Mapping[str, float]
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class ScenarioLeverSpec(BaseModel):
    name: str
    values: Sequence[float]
    description: Optional[str] = None


@dataclass
class ScenarioHints(BaseModel):
    levers: Sequence[str]
    kpis: Sequence[str]
    validation_targets: Mapping[str, str]


@dataclass
class PopulationHints(BaseModel):
    distributions: Mapping[str, Mapping[str, float]]
    roles: Mapping[str, float]
    geo_mix: Mapping[str, float]


@dataclass
class ModelEndpointConfig(BaseModel):
    """Configuration describing how to reach a hosted model endpoint."""

    provider: str
    model: Optional[str] = None
    model_env: Optional[str] = None
    api_key: Optional[str] = None
    api_key_env: Optional[str] = None
    base_url: Optional[str] = None
    base_url_env: Optional[str] = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    _DEFAULT_BASE_URLS: Mapping[str, str] = field(
        init=False, repr=False, default_factory=lambda: {"openai": "https://api.openai.com/v1"}
    )

    def __post_init__(self) -> None:
        if not (self.model or self.model_env):
            raise ValueError("ModelEndpointConfig requires 'model' or 'model_env' to be provided")

    def resolve_api_key(self, env: Optional[Mapping[str, str]] = None) -> Optional[str]:
        """Return an API key resolved from the provided mapping or the OS environment."""

        return self._resolve_reference(self.api_key, self.api_key_env, env, required=False)

    def resolve_base_url(self, env: Optional[Mapping[str, str]] = None) -> Optional[str]:
        """Return an endpoint base URL, defaulting to provider presets when available."""

        explicit = self._resolve_reference(self.base_url, self.base_url_env, env, required=False)
        if explicit:
            return explicit
        provider_key = self.provider.lower()
        return self._DEFAULT_BASE_URLS.get(provider_key)

    def resolve_model_id(self, env: Optional[Mapping[str, str]] = None) -> str:
        """Return the target model identifier, raising if no value is configured."""

        resolved = self._resolve_reference(self.model, self.model_env, env, required=True)
        if not resolved:
            raise ValueError("Model identifier could not be resolved")
        return resolved

    def client_options(self, env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
        """Produce keyword arguments for constructing an API client."""

        options: Dict[str, Any] = {"model": self.resolve_model_id(env)}
        base_url = self.resolve_base_url(env)
        if base_url:
            options["base_url"] = base_url
        api_key = self.resolve_api_key(env)
        if api_key:
            options["api_key"] = api_key
        if self.extra:
            options.update(self.extra)
        return options

    @staticmethod
    def _resolve_reference(
        value: Optional[str],
        env_var: Optional[str],
        env: Optional[Mapping[str, str]],
        *,
        required: bool,
    ) -> Optional[str]:
        if env_var:
            source = os.environ if env is None else env
            if env_var not in source:
                message = f"Environment variable {env_var} required but not set"
                if required:
                    raise ValueError(message)
                return None
            return source[env_var]
        if value:
            return value
        if required:
            raise ValueError("A value or environment reference must be supplied")
        return None


@dataclass
class RunProfile(BaseModel):
    models: Mapping[str, ModelEndpointConfig]
    runtime: Mapping[str, Any]
    storage: Mapping[str, str]
    observability: Mapping[str, Any]


@dataclass
class RunManifest(BaseModel):
    run_id: str
    scenario_id: str
    seed: int
    model_versions: Mapping[str, str]
    prompt_hashes: Mapping[str, str]
    tool_contracts: Mapping[str, str]
    lever_values: Mapping[str, Any]
    population_checksums: Mapping[str, str]
    dataset_checksums: Mapping[str, str]
    created_at: str
