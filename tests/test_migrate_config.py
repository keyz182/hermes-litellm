"""scripts/migrate_config.py on secret-free copies of the real config shapes (ghhooks, root, crew)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import stat
import sys
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from conftest import REPO

CONFIGS = REPO / "tests" / "fixtures" / "configs"
TODAY = date(2026, 10, 30)


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("migrate_config", REPO / "scripts" / "migrate_config.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve string annotations via sys.modules
    spec.loader.exec_module(module)
    return module


mc = _load_script()


def _home(tmp_path: Path, shape: str) -> Path:
    home = tmp_path / shape
    home.mkdir()
    shutil.copy(CONFIGS / f"{shape}.yaml", home / "config.yaml")
    (home / "config.yaml").chmod(0o600)
    return home


def _changed_lines(migration: mc.Migration) -> tuple[list[str], list[str]]:
    diff = migration.diff().splitlines()
    removed = [line[1:] for line in diff if line.startswith("-") and not line.startswith("---")]
    added = [line[1:] for line in diff if line.startswith("+") and not line.startswith("+++")]
    return removed, added


def test_ghhooks_shape(tmp_path: Path) -> None:
    m = mc.plan(_home(tmp_path, "ghhooks") / "config.yaml")
    assert m.renamed == (
        ".auxiliary.compression.provider",
        ".auxiliary.title_generation.provider",
        ".auxiliary.approval.provider",
    )
    assert m.overrides_added == ()
    assert m.entry_removed
    data = yaml.safe_load(m.new_text)
    assert "custom_providers" not in data
    assert "model_overrides" not in data
    assert data["auxiliary"]["approval"] == {"provider": "litellm", "model": "reason"}


def test_crew_shape_copies_every_context_length(tmp_path: Path) -> None:
    m = mc.plan(_home(tmp_path, "crew") / "config.yaml")
    assert len(m.renamed) == 8
    assert dict(m.overrides_added) == {
        "coder": 122880,
        "reason": 196608,
        "smart-routed": 32768,
        "complex-routed": 32768,
    }
    data = yaml.safe_load(m.new_text)
    assert data["model_overrides"]["litellm"]["smart-routed"] == {"context_window": 32768}
    assert "custom_providers" not in data
    assert data["moa"]["presets"]["default"]["aggregator"]["provider"] == "litellm"


def test_root_shape_keeps_comments_and_other_entries(tmp_path: Path) -> None:
    m = mc.plan(_home(tmp_path, "root") / "config.yaml")
    assert len(m.renamed) == 5
    data = yaml.safe_load(m.new_text)
    assert [e["name"] for e in data["custom_providers"]] == ["other"]
    assert data["model_overrides"] == {"litellm": {"reason": {"context_window": 196608}}}
    for line in m.old_text.splitlines():
        if "#" in line:
            assert line in m.new_text.splitlines(), f"lost: {line!r}"
    assert data["platforms"]["webhook"]["routes"]["demo"]["prompt"].startswith("GitHub event:")


def test_diff_touches_only_migrated_lines(tmp_path: Path) -> None:
    m = mc.plan(_home(tmp_path, "root") / "config.yaml")
    removed, added = _changed_lines(m)
    entry_lines = {
        "- name: litellm",
        "  base_url: https://litellm.test",
        "  api_mode: chat_completions",
        "  key_env: LITELLM_API_KEY",
        "  models:",
        "    reason:",
        "      context_length: 196608",
        "  model: deepinfra/deepseek-ai/DeepSeek-V4.1-Flash-1017",
    }
    for line in removed:
        assert "custom:litellm" in line or line in entry_lines, f"unexpected removal: {line!r}"
    for line in added:
        assert line.rstrip().endswith(": litellm") or line in {
            "model_overrides:",
            "  litellm:",
            "    reason:",
            "      context_window: 196608",
        }, f"unexpected addition: {line!r}"


def test_no_overrides_drops_context_lengths(tmp_path: Path) -> None:
    m = mc.plan(_home(tmp_path, "crew") / "config.yaml", copy_overrides=False)
    assert m.overrides_added == ()
    assert dict(m.overrides_dropped) == {
        "coder": 122880,
        "reason": 196608,
        "smart-routed": 32768,
        "complex-routed": 32768,
    }
    data = yaml.safe_load(m.new_text)
    assert "model_overrides" not in data
    assert "custom_providers" not in data
    assert "dropped context_length smart-routed=32768" in mc.summary(m)


def test_cli_no_overrides_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = _home(tmp_path, "root")
    assert mc.main([str(home), "--apply", "--no-overrides"]) == 0
    assert "dropped context_length reason=196608" in capsys.readouterr().out
    assert "model_overrides" not in yaml.safe_load((home / "config.yaml").read_text())


def test_existing_override_is_kept(tmp_path: Path) -> None:
    home = _home(tmp_path, "crew")
    cfg = home / "config.yaml"
    cfg.write_text(cfg.read_text() + "model_overrides:\n  litellm:\n    coder:\n      context_window: 65536\n")
    m = mc.plan(cfg)
    assert m.overrides_kept == ("coder",)
    assert yaml.safe_load(m.new_text)["model_overrides"]["litellm"]["coder"] == {"context_window": 65536}


def test_second_run_is_a_no_op(tmp_path: Path) -> None:
    cfg = _home(tmp_path, "crew") / "config.yaml"
    mc.apply(mc.plan(cfg), TODAY)
    again = mc.plan(cfg)
    assert not again.changed
    assert again.renamed == ()


def test_refuses_custom_litellm_inside_a_longer_string(tmp_path: Path) -> None:
    cfg = _home(tmp_path, "ghhooks") / "config.yaml"
    cfg.write_text(cfg.read_text() + "notes: was custom:litellm before\n")
    with pytest.raises(mc.MigrationError, match="still present"):
        mc.plan(cfg)


def test_refuses_a_file_ruamel_would_reformat(tmp_path: Path) -> None:
    cfg = _home(tmp_path, "ghhooks") / "config.yaml"
    cfg.write_text(cfg.read_text() + "mixed:\n  a:\n    - one\n  b:\n  - two\n")
    with pytest.raises(mc.MigrationError, match="round-trip"):
        mc.plan(cfg)


def test_apply_backs_up_and_keeps_mode(tmp_path: Path) -> None:
    home = _home(tmp_path, "crew")
    cfg = home / "config.yaml"
    original = cfg.read_text()
    m = mc.plan(cfg)
    backup = mc.apply(m, TODAY)
    assert backup.name == "config.yaml.bak-litellm-provider-20261030"
    assert backup.read_text() == original
    assert cfg.read_text() == m.new_text
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o600
    assert not list(home.glob(".config.yaml.migrate-*"))


def test_apply_never_overwrites_a_backup(tmp_path: Path) -> None:
    home = _home(tmp_path, "crew")
    cfg = home / "config.yaml"
    step4 = home / "config.yaml.bak-litellm-provider-20261030"
    step4.write_text("step 4 backup\n")
    backup = mc.apply(mc.plan(cfg), TODAY)
    assert backup.name == "config.yaml.bak-litellm-provider-20261030-migrate"
    assert step4.read_text() == "step 4 backup\n"


def test_apply_refuses_when_both_backup_names_exist(tmp_path: Path) -> None:
    home = _home(tmp_path, "crew")
    cfg = home / "config.yaml"
    original = cfg.read_text()
    for suffix in ("", "-migrate"):
        (home / f"config.yaml.bak-litellm-provider-20261030{suffix}").write_text("x\n")
    with pytest.raises(mc.MigrationError, match="both"):
        mc.apply(mc.plan(cfg), TODAY)
    assert cfg.read_text() == original


def test_apply_refuses_when_the_file_changed_after_plan(tmp_path: Path) -> None:
    home = _home(tmp_path, "crew")
    cfg = home / "config.yaml"
    m = mc.plan(cfg)
    cfg.write_text(cfg.read_text() + "edited: true\n")
    os.utime(cfg, ns=(m.mtime_ns + 10**9, m.mtime_ns + 10**9))
    with pytest.raises(mc.MigrationError, match="changed after it was read"):
        mc.apply(m, TODAY)
    assert "edited: true" in cfg.read_text()
    assert not list(home.glob("config.yaml.bak-*"))


def test_cli_dry_run_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = _home(tmp_path, "ghhooks")
    before = (home / "config.yaml").read_text()
    assert mc.main([str(home)]) == 0
    out = capsys.readouterr().out
    assert "+    provider: litellm" in out
    assert "dry run" in out
    assert (home / "config.yaml").read_text() == before
    assert not list(home.glob("config.yaml.bak-*"))


def test_cli_apply_then_already_migrated(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = _home(tmp_path, "ghhooks")
    assert mc.main([str(home), "--apply"]) == 0
    assert "backup:" in capsys.readouterr().out
    assert mc.main([str(home), "--apply"]) == 0
    assert "already migrated" in capsys.readouterr().out


def test_cli_error_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert mc.main([str(tmp_path / "missing")]) == 1
    assert "ERROR" in capsys.readouterr().err


def test_home_names() -> None:
    root = Path("/h")
    assert mc.home_dir("root", root) == root
    assert mc.home_dir("crew-worker", root) == root / "profiles" / "crew-worker"
    assert mc.home_dir("/x/y", root) == Path("/x/y")
