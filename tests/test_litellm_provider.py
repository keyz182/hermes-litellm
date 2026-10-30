"""Provider profile behaviour: discovery, catalog cache, limits, cost, /usage, home isolation."""

from __future__ import annotations

import copy
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

from agent.usage_pricing import CanonicalUsage

from conftest import Json, Plugin, fixture_body

GROUPS = "/model_group/info"
MODELS = "/v1/models?healthy_only=true"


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
    # Cold: answers None immediately (no blocking) and starts the warm (inline in tests).
    assert plugin.profile.get_model_context_length("reason") is None
    assert plugin.http.calls == [("key-a", GROUPS)]
    assert plugin.profile.get_model_context_length("reason") == 196608
    assert plugin.profile.get_max_tokens("reason") == 32768
    assert plugin.http.calls == [("key-a", GROUPS)], "a fresh cache must not refetch"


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
    assert plugin.http.calls[-1] == ("key-b", GROUPS)

    use_home("a", "key-a")
    assert plugin.profile.get_model_context_length("reason") == 196608


def test_fetch_models_intersects_with_model_groups(plugin: Plugin) -> None:
    groups = copy.deepcopy(fixture_body("model_group_info"))
    assert isinstance(groups, dict) and isinstance(groups["data"], list)
    groups["data"] = [r for r in groups["data"] if isinstance(r, dict) and r.get("model_group") == "reason"]
    _route(plugin, "key-a", MODELS, fixture_body("models_healthy_only"))
    _route(plugin, "key-a", GROUPS, groups)
    assert plugin.profile.fetch_models() == ["reason"]
    assert plugin.profile.get_model_context_length("reason") == 196608, "fetch_models seeds the cache"


def test_fetch_models_failure_returns_none(plugin: Plugin) -> None:
    _route(plugin, "key-a", MODELS, RuntimeError("down"))
    assert plugin.profile.fetch_models() is None


def test_usage_cost_uses_list_prices(plugin: Plugin) -> None:
    _route(plugin, "key-a", GROUPS, fixture_body("model_group_info"))
    plugin.catalog.refresh()
    cost = plugin.profile.get_usage_cost("reason", CanonicalUsage(input_tokens=1000, output_tokens=100))
    assert cost is not None
    assert cost.amount_usd == Decimal("1.23e-08") * 1000 + Decimal("1.08e-07") * 100
    assert (cost.status, cost.source) == ("estimated", "provider_models_api")
    assert plugin.profile.get_usage_cost("nope", CanonicalUsage(input_tokens=1)) is None


def test_account_usage_without_budget(plugin: Plugin) -> None:
    _route(plugin, "key-a", "/key/info", fixture_body("key_info"))
    snap = plugin.profile.fetch_account_usage()
    assert snap is not None and snap.available
    assert snap.provider == "litellm" and snap.windows == ()
    assert "Key: hermes-demo" in snap.details
    assert any("(no budget cap)" in d for d in snap.details)


def test_account_usage_with_exhausted_budget(plugin: Plugin) -> None:
    _route(plugin, "key-a", "/key/info", fixture_body("key_info_budget0"))
    snap = plugin.profile.fetch_account_usage()
    assert snap is not None
    assert [w.used_percent for w in snap.windows] == [100.0]


def test_account_usage_failure_is_reported_not_raised(plugin: Plugin) -> None:
    _route(plugin, "key-a", "/key/info", RuntimeError("HTTP Error 401: Unauthorized"))
    snap = plugin.profile.fetch_account_usage()
    assert snap is not None and not snap.available
    assert "401" in (snap.unavailable_reason or "")
