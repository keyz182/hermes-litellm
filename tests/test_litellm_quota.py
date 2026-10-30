"""litellm-quota 1.3.0: backend detection for the new ``litellm`` provider and the pricing label."""

from __future__ import annotations

import importlib.util
import io
import json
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
    spec.loader.exec_module(module)
    yield module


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


def test_fallback_model_is_found_without_custom_providers(quota: ModuleType, tmp_path: Path) -> None:
    _write_config(
        tmp_path,
        "model: {provider: nous, default: deepseek/deepseek-v4.1-flash-1017}\n"
        "fallback_providers:\n  - {provider: litellm, model: reason}\n",
    )
    assert quota._config_route("reason") == ("litellm", "")
    assert quota._backend_for("", "reason") == "litellm"
    assert quota._backend_for("", "deepseek/deepseek-v4.1-flash-1017") == "nous"


def test_primary_litellm_model_block(quota: ModuleType, tmp_path: Path) -> None:
    _write_config(tmp_path, "model: {provider: litellm, default: reason, base_url: https://litellm.test}\n")
    assert quota._backend_for("", "reason") == "litellm"


def test_live_route_wins_over_config(quota: ModuleType, tmp_path: Path) -> None:
    _write_config(tmp_path, "fallback_providers:\n  - {provider: litellm, model: reason}\n")
    quota._record_route(session_id="s1", model="reason", provider="openrouter", base_url="https://openrouter.ai/api/v1")
    assert quota._backend_for("s1", "reason") is None


class _Resp(io.BytesIO):
    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def test_pricing_line_is_per_million_tokens(quota: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.dumps(fixture_body("model_group_info")).encode()
    monkeypatch.setattr(quota.urllib.request, "urlopen", lambda req, timeout=5: _Resp(payload))
    line = quota._fetch_pricing()
    assert line is not None
    assert "reason: $0.012 in / $0.108 out per 1M tokens" in line
    assert "per k" not in line
