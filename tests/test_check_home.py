"""scripts/check_home.py against temporary homes, with the real hermes resolver and the real plugin loader."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from conftest import REPO


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_home", REPO / "scripts" / "check_home.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve string annotations via sys.modules
    spec.loader.exec_module(module)
    return module


ch = _load_script()

MIGRATED = """\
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
    model: coder
model_overrides:
  litellm:
    reason:
      context_window: 196608
"""

BACKUP = """\
custom_providers:
- name: litellm
  base_url: https://litellm.test
  key_env: LITELLM_API_KEY
  models:
    reason:
      context_length: 196608
"""


def _setup(use_home: Callable[[str, str], Path], config: str, backup: str | None = BACKUP) -> Path:
    home = use_home("h", "key-h")
    (home / "config.yaml").write_text(config)
    if backup is not None:
        (home / "config.yaml.bak-litellm-provider-20261030").write_text(backup)
    return home


def _failures(findings: list[object]) -> list[str]:
    return [f.message for f in findings if not f.ok]


def test_migrated_home_passes(use_home: Callable[[str, str], Path]) -> None:
    findings = ch.check(_setup(use_home, MIGRATED))
    assert _failures(findings) == []
    messages = [f.message for f in findings]
    assert "provider profile: LiteLLMProfile" in messages
    assert "slots with provider litellm: 3" in messages
    assert any(m.startswith(".auxiliary.title_generation (reason): provider=litellm") for m in messages)
    assert any("model_overrides.litellm.reason.context_window=196608" in m for m in messages)
    assert not any("key-h" in m for m in messages), "key value leaked into output"


def test_leftover_custom_litellm_fails(use_home: Callable[[str, str], Path]) -> None:
    config = MIGRATED + "delegation:\n  provider: custom:litellm\n"
    assert _failures(ch.check(_setup(use_home, config))) == ["'custom:litellm' occurrences: 1"]


def test_slot_without_a_key_fails(use_home: Callable[[str, str], Path], monkeypatch: pytest.MonkeyPatch) -> None:
    home = _setup(use_home, MIGRATED)
    monkeypatch.delenv("LITELLM_API_KEY")
    failures = _failures(ch.check(home))
    assert len(failures) == 3
    assert all("key=NO" in f or "resolve failed" in f for f in failures)


def test_missing_override_fails(use_home: Callable[[str, str], Path]) -> None:
    config = MIGRATED.split("model_overrides:")[0]
    failures = _failures(ch.check(_setup(use_home, config)))
    assert failures == [
        "model_overrides.litellm.reason.context_window=None (backup config.yaml.bak-litellm-provider-20261030: 196608)"
    ]


def test_no_backup_skips_the_override_check(use_home: Callable[[str, str], Path]) -> None:
    findings = ch.check(_setup(use_home, MIGRATED, backup=None))
    assert _failures(findings) == []
    assert any("no backup" in f.message for f in findings)


def test_home_without_litellm_slots_fails(use_home: Callable[[str, str], Path]) -> None:
    config = "model:\n  provider: nous\n  default: x\n"
    assert _failures(ch.check(_setup(use_home, config, backup=None))) == ["slots with provider litellm: 0"]


def test_main_exit_codes(use_home: Callable[[str, str], Path], capsys: pytest.CaptureFixture[str]) -> None:
    home = _setup(use_home, MIGRATED)
    assert ch.main([str(home)]) == 0
    assert "PASS" in capsys.readouterr().out
    (home / "config.yaml").write_text(MIGRATED + "x: custom:litellm\n")
    assert ch.main([str(home)]) == 1
    assert "1 FAILED" in capsys.readouterr().out
    assert ch.main([]) == 2
