"""Tests for model endpoint configuration resolution."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from policy_scenario_simulator.data.models import ModelEndpointConfig, RunProfile


def test_model_endpoint_resolves_env_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOOL_MODEL", "gpt-4o-mini")
    cfg = ModelEndpointConfig(provider="openai", model_env="TOOL_MODEL")
    assert cfg.resolve_model_id() == "gpt-4o-mini"


def test_model_endpoint_prefers_explicit_base_url() -> None:
    cfg = ModelEndpointConfig(
        provider="openai",
        model="gpt-4o-mini",
        base_url="https://azure.example.com/openai",
    )
    assert cfg.resolve_base_url({}) == "https://azure.example.com/openai"


def test_model_endpoint_defaults_openai_base_url() -> None:
    cfg = ModelEndpointConfig(provider="openai", model="gpt-4o-mini")
    assert cfg.resolve_base_url({}) == "https://api.openai.com/v1"


def test_model_endpoint_resolves_base_url_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://azure.example.com/api")
    cfg = ModelEndpointConfig(
        provider="openai",
        model="gpt-4o-mini",
        base_url_env="OPENAI_BASE_URL",
    )
    assert cfg.resolve_base_url() == "https://azure.example.com/api"


def test_model_endpoint_client_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLICY_LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://azure.example.com/api")
    monkeypatch.setenv("OPENAI_API_KEY", "secret-key")
    cfg = ModelEndpointConfig(
        provider="openai",
        model_env="POLICY_LLM_MODEL",
        base_url_env="OPENAI_BASE_URL",
        api_key_env="OPENAI_API_KEY",
        extra={"timeout": 30},
    )
    options = cfg.client_options()
    assert options == {
        "model": "gpt-4o-mini",
        "base_url": "https://azure.example.com/api",
        "api_key": "secret-key",
        "timeout": 30,
    }


def test_model_endpoint_missing_env_var_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = ModelEndpointConfig(provider="openai", model="gpt-4o-mini", api_key_env="OPENAI_API_KEY")
    assert cfg.resolve_api_key({}) is None


def test_model_endpoint_requires_model() -> None:
    with pytest.raises(ValueError):
        ModelEndpointConfig(provider="openai")


def test_run_profile_deserialises_model_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.loads(Path("configs/run_profile_lowcost.json").read_text())
    profile = RunProfile.from_dict(payload)
    monkeypatch.setenv("POLICY_LLM_MODEL", "gpt-4o-mini")
    endpoint = profile.models["policy_llm"]
    assert endpoint.provider == "openai"
    assert endpoint.resolve_model_id() == "gpt-4o-mini"
