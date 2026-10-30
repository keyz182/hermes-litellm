"""nous-quota-fallback: unit behaviour, plus the real PluginManager path including plugins.enabled gating."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import httpx
import openai
import pytest
from agent.error_classifier import _NOUS_USAGE_WINDOW_402_CODE, FailoverReason, classify_api_error

from conftest import REPO

PLUGIN_DIR = REPO / "nous-quota-fallback"


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("nous_quota_fallback_under_test", PLUGIN_DIR / "__init__.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _window_402(code: str = _NOUS_USAGE_WINDOW_402_CODE) -> openai.APIStatusError:
    error = {"message": "Included usage exhausted; resets at 00:27 UTC", "code": code}
    resp = httpx.Response(
        402,
        json={"error": error},
        request=httpx.Request("POST", "https://inference-api.nousresearch.com/v1/chat/completions"),
    )
    return openai.APIStatusError("usage window", response=resp, body=error)


def test_window_402_becomes_billing_with_fallback() -> None:
    mod = _load_module()
    verdict = mod.classify(
        provider="Nous", status_code=402, error_code=_NOUS_USAGE_WINDOW_402_CODE.upper(), error_body={}, model="m"
    )
    assert verdict is not None
    assert (verdict["reason"], verdict["should_fallback"], verdict["retryable"]) == ("billing", True, False)
    assert verdict["error_context"]["usage_window"] is True


@pytest.mark.parametrize(
    ("provider", "status", "code"),
    [
        ("nous", 402, "insufficient_credits"),
        ("nous", 429, _NOUS_USAGE_WINDOW_402_CODE),
        ("openrouter", 402, _NOUS_USAGE_WINDOW_402_CODE),
        ("", 402, _NOUS_USAGE_WINDOW_402_CODE),
    ],
)
def test_everything_else_is_declined(provider: str, status: int, code: str) -> None:
    mod = _load_module()
    assert mod.classify(provider=provider, status_code=status, error_code=code, error_body={}) is None


def _reset_plugin_managers() -> None:
    import hermes_cli.plugins as plugins_mod

    plugins_mod._plugin_manager = None
    plugins_mod._reset_plugin_managers_for_tests()
    for name in list(sys.modules):
        if "nous_quota_fallback" in name or "nous-quota-fallback" in name:
            del sys.modules[name]


@pytest.fixture
def nous_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    (tmp_path / "plugins").mkdir()
    (tmp_path / "plugins" / "nous-quota-fallback").symlink_to(PLUGIN_DIR, target_is_directory=True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _reset_plugin_managers()
    yield tmp_path
    _reset_plugin_managers()


def test_enabled_plugin_turns_core_no_fallback_into_fallback(nous_home: Path) -> None:
    (nous_home / "config.yaml").write_text("plugins:\n  enabled: [nous-quota-fallback]\n")
    verdict = classify_api_error(_window_402(), provider="nous", model="deepseek/deepseek-v4.1-flash-1017")
    assert verdict.reason == FailoverReason.billing
    assert (verdict.should_fallback, verdict.retryable) == (True, False)
    assert verdict.error_context.get("usage_window") is True


def test_installed_but_not_enabled_keeps_core_behaviour(nous_home: Path) -> None:
    (nous_home / "config.yaml").write_text("plugins:\n  enabled: []\n")
    verdict = classify_api_error(_window_402(), provider="nous", model="deepseek/deepseek-v4.1-flash-1017")
    assert verdict.reason == FailoverReason.billing
    assert verdict.should_fallback is False, "core default: no fallback on a usage window"
