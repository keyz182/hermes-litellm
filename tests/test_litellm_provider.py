"""Provider profile behaviour: discovery, catalog cache, limits, capabilities, cost, /usage, home isolation."""

from __future__ import annotations

import copy
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

from agent.account_usage import fetch_account_usage as core_fetch_account_usage
from agent.usage_pricing import CanonicalUsage, estimate_usage_cost
from hermes_sdk.models import AccountUsage
from providers.model import usage_snapshot

from conftest import Json, Plugin, fixture_body

GROUPS = "/model_group/info"
MODEL_INFO = "/model/info"
MODELS = "/v1/models?healthy_only=true"
FLASH = "deepinfra/deepseek-ai/DeepSeek-V4.1-Flash-1017"


def _route(plugin: Plugin, key: str, path: str, payload: Json | Exception) -> None:
    plugin.http.routes[(key, path)] = payload


def test_profile_is_discovered_from_the_home_plugin_dir(plugin: Plugin) -> None:
    assert type(plugin.profile).__name__ == "LiteLLMProfile"
    assert plugin.profile.name == "litellm"
    assert plugin.profile.env_vars == ("LITELLM_API_KEY", "LITELLM_BASE_URL")
    assert plugin.profile.base_url == "https://litellm.test"
    assert callable(plugin.profile.classify_api_error)


def test_cold_lookup_returns_none_then_serves_the_warmed_cache(plugin: Plugin) -> None:
    _route(plugin, "key-a", GROUPS, fixture_body("model_group_info"))
    _route(plugin, "key-a", MODEL_INFO, fixture_body("model_info"))
    # Cold: answers None immediately (no blocking) and starts the warm (inline in tests).
    assert plugin.profile.get_model_context_length("reason") is None
    assert plugin.http.calls == [("key-a", GROUPS), ("key-a", MODEL_INFO)]
    assert plugin.profile.get_model_context_length("reason") == 196608
    assert plugin.profile.get_max_tokens("reason") == 32768
    assert plugin.http.calls == [("key-a", GROUPS), ("key-a", MODEL_INFO)], "a fresh cache must not refetch"


def test_live_context_length_warms_on_cold_cache_without_poisoning_foreign_targets(plugin: Plugin) -> None:
    other_groups = copy.deepcopy(fixture_body("model_group_info"))
    assert isinstance(other_groups, dict) and isinstance(other_groups["data"], list)
    for row in other_groups["data"]:
        assert isinstance(row, dict)
        row["max_input_tokens"] = 4096.0
    _route(plugin, "key-a", GROUPS, fixture_body("model_group_info"))
    _route(plugin, "key-foreign", GROUPS, other_groups)

    assert plugin.profile.live_context_length("reason", api_key="key-foreign") == 4096
    assert plugin.catalog.cached_names() is None, "foreign key must not populate home cache"
    assert plugin.profile.live_context_length("reason") == 196608
    assert plugin.profile.get_model_context_length("reason") == 196608


def test_unknown_model_falls_back_to_profile_default(plugin: Plugin) -> None:
    _route(plugin, "key-a", GROUPS, fixture_body("model_group_info"))
    plugin.catalog.refresh()
    assert plugin.profile.get_model_context_length("nope") is None
    assert plugin.profile.get_max_tokens("nope") is None


def test_failed_refresh_keeps_the_last_good_data(plugin: Plugin, monkeypatch) -> None:
    _route(plugin, "key-a", GROUPS, fixture_body("model_group_info"))
    plugin.catalog.refresh()
    monkeypatch.setattr(plugin.catalog, "TTL_SECONDS", 0.0)
    _route(plugin, "key-a", GROUPS, RuntimeError("proxy down"))
    assert plugin.profile.get_model_context_length("reason") == 196608
    assert plugin.http.calls[-1] == ("key-a", GROUPS), "expired cache should have tried a refresh"


def test_failing_proxy_is_retried_at_most_once_per_floor(plugin: Plugin) -> None:
    _route(plugin, "key-a", GROUPS, RuntimeError("proxy down"))
    for _ in range(5):
        assert plugin.profile.get_model_context_length("reason") is None
    assert plugin.http.calls == [("key-a", GROUPS)]


def test_caches_are_isolated_per_home(plugin: Plugin, use_home: Callable[[str, str], Path]) -> None:
    small = copy.deepcopy(fixture_body("model_group_info"))
    assert isinstance(small, dict) and isinstance(small["data"], list)
    for row in small["data"]:
        assert isinstance(row, dict)
        row["max_input_tokens"] = 8192.0
    _route(plugin, "key-a", GROUPS, fixture_body("model_group_info"))
    _route(plugin, "key-b", GROUPS, small)
    plugin.catalog.refresh()
    assert plugin.profile.get_model_context_length("reason") == 196608

    use_home("b", "key-b")  # same process, same module, another home and key
    assert plugin.profile.get_model_context_length("reason") is None  # B is cold: A's data must not leak
    assert plugin.profile.get_model_context_length("reason") == 8192
    assert ("key-b", GROUPS) in plugin.http.calls

    use_home("a", "key-a")
    assert plugin.profile.get_model_context_length("reason") == 196608


def test_fetch_models_filters_dead_non_chat_and_unhealthy(plugin: Plugin) -> None:
    models = {
        "object": "list",
        "data": [
            {"id": "reason"},
            {"id": "embed"},
            {"id": "sick"},
            {"id": "orphan"},
        ],
    }
    groups = {
        "data": [
            {"model_group": "reason", "mode": "chat", "health_status": "healthy", "max_input_tokens": 196608.0},
            {"model_group": "embed", "mode": "embedding", "health_status": "healthy", "max_input_tokens": 8192.0},
            {"model_group": "sick", "mode": "chat", "health_status": "unhealthy", "max_input_tokens": 196608.0},
        ]
    }
    _route(plugin, "key-a", MODELS, models)
    _route(plugin, "key-a", GROUPS, groups)
    assert plugin.profile.fetch_models() == ["reason"]
    assert plugin.profile.get_model_context_length("reason") == 196608, "fetch_models seeds the cache"


def test_fetch_models_forwards_timeout_and_avoids_cache_poisoning(plugin: Plugin, monkeypatch) -> None:
    seen: list[tuple[str, str, float]] = []

    def fake_get_json(path: str, *, api_key: str, base: str | None = None, timeout: float = 5.0) -> Json:
        seen.append((api_key, path, timeout))
        if path == MODELS:
            return fixture_body("models_healthy_only")
        if path == GROUPS:
            return fixture_body("model_group_info")
        raise RuntimeError(f"unrouted {path}")

    monkeypatch.setattr(plugin.catalog, "get_json", fake_get_json)
    assert plugin.profile.fetch_models(api_key="key-other", base_url="https://other.test/v1", timeout=12.5) is not None
    assert ("key-other", MODELS, 12.5) in seen
    assert ("key-other", GROUPS, 12.5) in seen
    assert plugin.catalog.cached_names() is None, "foreign target must not pollute home cache"


def test_fetch_models_failure_returns_none(plugin: Plugin) -> None:
    _route(plugin, "key-a", MODELS, RuntimeError("down"))
    assert plugin.profile.fetch_models() is None


def test_capabilities_reasoning_session_metadata_and_vision(plugin: Plugin) -> None:
    groups = copy.deepcopy(fixture_body("model_group_info"))
    assert isinstance(groups, dict) and isinstance(groups["data"], list)
    for row in groups["data"]:
        assert isinstance(row, dict)
        if row.get("model_group") == FLASH:
            row["supported_reasoning_efforts"] = ["low", "medium", "high"]
    _route(plugin, "key-a", GROUPS, groups)
    plugin.catalog.refresh()

    # "reason" has supports_reasoning=False and no reasoning_effort param → ()
    assert plugin.profile.supported_reasoning_efforts("reason") == ()
    assert plugin.profile.build_api_kwargs_extras(
        model="reason", reasoning_config={"enabled": True, "effort": "high"}, supports_reasoning=True
    ) == ({}, {})

    # FLASH supports low/medium/high → clamp xhigh down to high
    assert plugin.profile.supported_reasoning_efforts(FLASH) == ("low", "medium", "high")
    assert plugin.profile.build_api_kwargs_extras(
        model=FLASH, reasoning_config={"enabled": True, "effort": "xhigh"}, supports_reasoning=True
    ) == ({}, {"reasoning_effort": "high"})

    assert plugin.profile.build_extra_body(session_id="sess-123") == {"metadata": {"session_id": "sess-123"}}
    assert plugin.profile.build_extra_body(session_id=None) == {}
    assert plugin.profile.default_vision_model() == FLASH


def test_usage_cost_uses_cache_rates_from_model_info(plugin: Plugin) -> None:
    model_info = copy.deepcopy(fixture_body("model_info"))
    assert isinstance(model_info, dict) and isinstance(model_info["data"], list)
    for row in model_info["data"]:
        if isinstance(row, dict) and row.get("model_name") == FLASH and isinstance(row.get("model_info"), dict):
            row["model_info"]["cache_creation_input_token_cost"] = 1.75e-07
    _route(plugin, "key-a", GROUPS, fixture_body("model_group_info"))
    _route(plugin, "key-a", MODEL_INFO, model_info)
    plugin.catalog.refresh()

    usage = CanonicalUsage(input_tokens=1000, output_tokens=100, cache_read_tokens=2000, cache_write_tokens=500)
    raw = plugin.profile.get_usage_cost(FLASH, usage)
    assert raw is not None
    expected = (
        Decimal("1.4e-07") * 1000 + Decimal("4.2e-07") * 100 + Decimal("4.2e-09") * 2000 + Decimal("1.75e-07") * 500
    )
    assert raw["status"] == "estimated"
    assert isinstance(raw["amount_usd"], float)
    assert raw["amount_usd"] == float(expected)
    assert "breakdown" in raw and set(raw["breakdown"]) == {"input", "output", "cache_read", "cache_write"}
    assert any("model/info" in n for n in raw.get("notes", ()))

    result = estimate_usage_cost(FLASH, usage, provider="litellm")
    assert result.status == "estimated"
    assert result.source == "provider_cost_api"
    assert result.amount_usd == Decimal(str(float(expected)))
    assert plugin.profile.get_usage_cost("nope", CanonicalUsage(input_tokens=1)) is None


def test_usage_cost_uses_live_model_info_cache_read_rate(plugin: Plugin) -> None:
    _route(plugin, "key-a", GROUPS, fixture_body("model_group_info"))
    _route(plugin, "key-a", MODEL_INFO, fixture_body("model_info"))
    plugin.catalog.refresh()

    usage = CanonicalUsage(input_tokens=1000, output_tokens=100, cache_read_tokens=2000)
    raw = plugin.profile.get_usage_cost(FLASH, usage)
    assert raw is not None
    expected = Decimal("1.4e-07") * 1000 + Decimal("4.2e-07") * 100 + Decimal("4.2e-09") * 2000
    assert raw["amount_usd"] == float(expected)
    assert any("model/info" in n for n in raw.get("notes", ()))


def test_usage_cost_falls_back_to_input_rate_without_model_info(plugin: Plugin) -> None:
    _route(plugin, "key-a", GROUPS, fixture_body("model_group_info"))
    plugin.catalog.refresh()
    usage = CanonicalUsage(input_tokens=1000, output_tokens=100, cache_read_tokens=2000)
    raw = plugin.profile.get_usage_cost("reason", usage)
    assert raw is not None
    expected = Decimal("1.23e-08") * 3000 + Decimal("1.08e-07") * 100
    assert raw["amount_usd"] == float(expected)
    assert any("unavailable" in n for n in raw.get("notes", ()))


def test_account_usage_without_budget(plugin: Plugin) -> None:
    _route(plugin, "key-a", "/key/info", fixture_body("key_info"))
    usage = plugin.profile.fetch_account_usage()
    assert isinstance(usage, AccountUsage)
    assert usage.provider == "litellm" and usage.windows == ()
    assert "Key: hermes-demo" in usage.details
    assert any("(no budget cap)" in d for d in usage.details)

    snap = core_fetch_account_usage("litellm", base_url="https://litellm.test", api_key="key-a")
    assert snap is not None and snap.available
    assert snap.provider == "litellm"


def test_account_usage_with_exhausted_budget(plugin: Plugin) -> None:
    _route(plugin, "key-a", "/key/info", fixture_body("key_info_budget0"))
    usage = plugin.profile.fetch_account_usage()
    assert isinstance(usage, AccountUsage)
    assert [w.used_percent for w in usage.windows] == [100.0]
    snap = usage_snapshot("litellm", usage)
    assert snap.available and snap.windows[0].used_percent == 100.0


def test_account_usage_rich_budgets_and_health_signals(plugin: Plugin) -> None:
    payload = copy.deepcopy(fixture_body("key_info"))
    assert isinstance(payload, dict) and isinstance(payload["info"], dict)
    info = payload["info"]
    info["team_id"] = "team-1"
    info["budget_limits"] = {"1h": {"max_budget": 1.0, "current_spend": 0.25, "reset_at": "2026-11-01T01:00:00Z"}}
    info["model_max_budget"] = {"reason": {"budget_limit": 5.0, "time_period": "30d"}}
    info["model_max_budget_usage"] = {"reason": {"current_spend": 1.0, "budget_reset_at": "2026-12-01T00:00:00Z"}}
    info["soft_budget"] = 10.0
    info["status"] = "expired"
    info["blocked"] = True
    info["expires"] = "2026-12-31T00:00:00Z"
    info["rpm_limit"] = 60
    info["tpd_limit"] = 100000
    info["models"] = [f"m{i}" for i in range(10)]

    _route(plugin, "key-a", "/key/info", payload)
    _route(
        plugin,
        "key-a",
        "/team/info?team_id=team-1",
        {"team_info": {"team_alias": "homelab", "max_budget": 20.0, "spend": 4.0, "budget_duration": "30d"}},
    )

    usage = plugin.profile.fetch_account_usage()
    assert isinstance(usage, AccountUsage)
    labels = [w.label for w in usage.windows]
    assert any("1h" in lbl for lbl in labels)
    assert any(w.scope == "model" and "reason" in w.label and w.used_percent == 20.0 for w in usage.windows)
    assert any("Team budget $20.00 / 30d" in lbl for lbl in labels)
    assert "Team: homelab" in usage.details
    assert "Soft budget: $10.00" in usage.details
    assert "Status: expired" in usage.details
    assert "Blocked: yes" in usage.details
    assert "Expires: 2026-12-31" in usage.details
    assert "Limits: rpm_limit 60, tpd_limit 100000" in usage.details
    assert any("(+2 more)" in d for d in usage.details)
    assert not any("(no budget cap)" in d for d in usage.details)


def test_account_usage_failure_is_reported_not_raised(plugin: Plugin) -> None:
    _route(plugin, "key-a", "/key/info", RuntimeError("HTTP Error 401: Unauthorized"))
    usage = plugin.profile.fetch_account_usage()
    assert isinstance(usage, AccountUsage)
    assert "401" in usage.unavailable_reason
    snap = usage_snapshot("litellm", usage)
    assert not snap.available
