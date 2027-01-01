"""scripts/check_home.py against a temporary home, with the real hermes resolver and the real plugin loader.

Only the plugin's HTTP call (``catalog.get_json``) is faked; it serves the step-0 /model_group/info fixture.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

from conftest import REPO, Plugin, fixture_body


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_home", REPO / "scripts" / "check_home.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve string annotations via sys.modules
    spec.loader.exec_module(module)
    return module


ch = _load_script()
GROUPS = "/model_group/info"
FLASH = "deepinfra/deepseek-ai/DeepSeek-V4.1-Flash-1017"

MIGRATED = f"""\
model:
  provider: nous
  default: deepseek/deepseek-v4.1-flash-1017
fallback_providers:
- provider: litellm
  model: reason
auxiliary:
  title_generation:
    provider: litellm
    model: reason
    base_url: https://litellm.test
moa:
  aggregator:
    provider: litellm
    model: {FLASH}
"""


@pytest.fixture
def home(plugin: Plugin) -> Path:
    """Home ``a`` (key ``key-a``) with the litellm plugin loaded and /model_group/info served from the fixture."""
    plugin.http.routes[("key-a", GROUPS)] = fixture_body("model_group_info")
    return Path(os.environ["HERMES_HOME"])


def _check(home: Path, config: str) -> list[ch.Finding]:
    (home / "config.yaml").write_text(config)
    return ch.check(home)


def _failures(findings: list[ch.Finding]) -> list[str]:
    return [f.message for f in findings if not f.ok]


def test_migrated_home_passes(home: Path) -> None:
    findings = _check(home, MIGRATED)
    assert _failures(findings) == []
    messages = [f.message for f in findings]
    assert "provider profile: LiteLLMProfile" in messages
    assert "slots with provider litellm: 3" in messages
    assert any(m.startswith(".auxiliary.title_generation (reason): provider=litellm") for m in messages)
    assert "context reason: 196608" in messages
    assert f"context {FLASH}: 1048576" in messages
    assert not any("key-a" in m for m in messages), "key value leaked into output"


def test_comment_mentioning_custom_litellm_passes(home: Path) -> None:
    findings = _check(home, "# previously custom:litellm\n" + MIGRATED)
    assert _failures(findings) == []


def test_empty_model_slot_does_not_fail_context_check(home: Path) -> None:
    config = MIGRATED + "auxiliary:\n  helper:\n    provider: litellm\n"
    assert _failures(_check(home, config)) == []


def test_nous_quota_fallback_without_on_usage_window_fails(home: Path) -> None:
    config = MIGRATED + "plugins:\n  enabled:\n  - nous-quota-fallback\n"
    failures = _failures(_check(home, config))
    assert len(failures) == 1
    assert "on_usage_window" in failures[0]


def test_nous_quota_fallback_with_on_usage_window_passes(home: Path) -> None:
    config = MIGRATED + "plugins:\n  enabled:\n  - nous-quota-fallback\nfallback:\n  on_usage_window: true\n"
    assert _failures(_check(home, config)) == []


def test_pinned_context_is_reported(home: Path) -> None:
    config = MIGRATED + "model_overrides:\n  litellm:\n    reason:\n      context_window: 131072\n"
    messages = [f.message for f in _check(home, config)]
    assert "context reason: 196608 (pinned 131072 in model_overrides)" in messages


def test_model_unknown_to_the_catalog_fails(home: Path) -> None:
    config = MIGRATED.replace(FLASH, "coder")
    assert _failures(_check(home, config)) == ["context coder: UNKNOWN to the plugin"]


def test_catalog_unreachable_fails(home: Path, plugin: Plugin) -> None:
    plugin.http.routes[("key-a", GROUPS)] = TimeoutError("proxy down")
    assert _failures(_check(home, MIGRATED)) == ["context: /model_group/info failed for this home's key"]


def test_leftover_custom_litellm_fails(home: Path) -> None:
    config = MIGRATED + "delegation:\n  provider: custom:litellm\n"
    assert _failures(_check(home, config)) == ["'custom:litellm' occurrences: 1"]


def test_slot_without_a_key_fails(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_API_KEY")
    failures = _failures(_check(home, MIGRATED))
    slot_failures = [f for f in failures if not f.startswith("context")]
    assert len(slot_failures) == 3
    assert all("key=NO" in f or "resolve failed" in f for f in slot_failures)


def test_home_without_litellm_slots_fails(home: Path) -> None:
    config = "model:\n  provider: nous\n  default: x\n"
    assert _failures(_check(home, config)) == ["slots with provider litellm: 0"]


def test_main_exit_codes(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (home / "config.yaml").write_text(MIGRATED)
    assert ch.main([str(home)]) == 0
    assert "PASS" in capsys.readouterr().out
    (home / "config.yaml").write_text(MIGRATED + "x: custom:litellm\n")
    assert ch.main([str(home)]) == 1
    assert "1 FAILED" in capsys.readouterr().out
    assert ch.main([]) == 2
