"""litellm-quota 1.4.0: backend detection, /v1 stripping, home isolation, retry floor, pricing, fallback banner."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

from conftest import REPO, fixture_body

PLUGIN = REPO / "litellm-quota" / "__init__.py"


@pytest.fixture
def quota(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("LITELLM_API_KEY", "key-a")
    monkeypatch.setenv("LITELLM_BASE_URL", "https://litellm.test")
    spec = importlib.util.spec_from_file_location("litellm_quota_under_test", PLUGIN)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve string annotations via sys.modules
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def _write_config(home: Path, text: str) -> None:
    (home / "config.yaml").write_text(text)


@pytest.mark.parametrize(
    ("provider", "base_url", "expected"),
    [
        ("litellm", "", "litellm"),
        ("custom:litellm", "", "litellm"),
        ("custom", "https://litellm.test/v1", "litellm"),
        ("nous", "", "nous"),
        ("openrouter", "https://openrouter.ai/api/v1", None),
    ],
)
def test_backend_classification(quota: ModuleType, provider: str, base_url: str, expected: str | None) -> None:
    assert quota._classify(provider, base_url) == expected


def test_api_root_strips_trailing_v1(quota: ModuleType) -> None:
    assert quota._api_root("https://proxy.example/v1") == "https://proxy.example"
    assert quota._api_root("https://proxy.example/v1/") == "https://proxy.example"
    assert quota._api_root("https://proxy.example") == "https://proxy.example"


def test_fallback_model_is_found_without_custom_providers(quota: ModuleType, tmp_path: Path) -> None:
    _write_config(
        tmp_path,
        "model: {provider: nous, default: deepseek/deepseek-v4.1-flash-1017}\n"
        "fallback_providers:\n  - {provider: litellm, model: reason}\n",
    )
    assert quota._config_route("reason") == ("litellm", "")
    assert quota._backend_for("", "reason") == "litellm"
    assert quota._backend_for("", "deepseek/deepseek-v4.1-flash-1017") == "nous"


def test_providers_dict_route_lookup(quota: ModuleType, tmp_path: Path) -> None:
    _write_config(
        tmp_path,
        "providers:\n  myproxy:\n    base_url: https://litellm.test/v1\n    models: [reason]\n",
    )
    assert quota._config_route("reason") == ("custom:myproxy", "https://litellm.test/v1")
    assert quota._backend_for("", "reason") == "litellm"


def test_providers_dict_api_field_route_lookup(quota: ModuleType, tmp_path: Path) -> None:
    _write_config(
        tmp_path,
        "providers:\n  myproxy:\n    api: https://litellm.test/v1\n    models: [reason]\n",
    )
    assert quota._config_route("reason") == ("custom:myproxy", "https://litellm.test/v1")
    assert quota._backend_for("", "reason") == "litellm"


def test_primary_litellm_model_block(quota: ModuleType, tmp_path: Path) -> None:
    _write_config(tmp_path, "model: {provider: litellm, default: reason, base_url: https://litellm.test}\n")
    assert quota._backend_for("", "reason") == "litellm"


def test_live_route_wins_over_config(quota: ModuleType, tmp_path: Path) -> None:
    _write_config(tmp_path, "fallback_providers:\n  - {provider: litellm, model: reason}\n")
    quota._record_route(session_id="s1", model="reason", provider="openrouter", base_url="https://openrouter.ai/api/v1")
    assert quota._backend_for("s1", "reason") is None


def test_zero_budget_reports_100_percent(quota: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        quota, "_get_json", lambda path, api_key, base=None, timeout=5.0: fixture_body("key_info_budget0")
    )
    line = quota._fetch_budget()
    assert line is not None
    assert "(100.0%)" in line


def test_invalid_ttl_falls_back_to_default(quota: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_QUOTA_TTL", "60s")
    assert quota._ttl_seconds() == quota.DEFAULT_TTL


def test_pricing_line_puts_active_model_first(quota: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "data": [
            {"model_group": f"m{i}", "input_cost_per_token": 1e-6 * (i + 1), "output_cost_per_token": 2e-6 * (i + 1)}
            for i in range(8)
        ]
    }
    monkeypatch.setattr(quota, "_cached_provider_prices", lambda: None)
    monkeypatch.setattr(quota, "_get_json", lambda path, api_key, base=None, timeout=5.0: payload)
    line = quota._fetch_pricing("m7")
    assert line is not None
    assert line.lstrip().startswith("m7:")
    assert "per 1M tokens" in line
    assert "per k" not in line


def test_cache_is_isolated_per_home_and_respects_retry_floor(
    quota: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home_a = tmp_path / "a"
    home_b = tmp_path / "b"
    home_a.mkdir()
    home_b.mkdir()
    _write_config(home_a, "model: {provider: litellm, default: reason}\n")
    _write_config(home_b, "model: {provider: litellm, default: reason}\n")

    calls: list[str] = []

    def fake_fetch(active_model: str = "") -> str | None:
        calls.append(active_model)
        if len(calls) == 1:
            return "[LiteLLM quota] home-a"
        raise RuntimeError("proxy down")

    monkeypatch.setitem(quota._FETCHERS, "litellm", fake_fetch)
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    assert quota._quota_text("s1", "reason") == "[LiteLLM quota] home-a"

    monkeypatch.setenv("HERMES_HOME", str(home_b))
    assert quota._quota_text("s1", "reason") is None
    assert quota._quota_text("s1", "reason") is None
    assert len(calls) == 2, "retry floor must suppress repeat fetch within cooldown"


def test_fallback_active_banner(quota: ModuleType, tmp_path: Path) -> None:
    _write_config(
        tmp_path,
        "model: {provider: nous, default: primary-m}\nfallback_providers:\n  - {provider: litellm, model: reason}\n",
    )
    quota._record_route(session_id="s1", model="reason", provider="litellm", base_url="https://litellm.test")
    banner = quota._fallback_line("s1", "reason")
    assert banner == "[Fallback active] running on litellm/reason (primary: nous/primary-m)"
    assert quota._fallback_line("s1", "primary-m") is None
