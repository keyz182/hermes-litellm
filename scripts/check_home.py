#!/usr/bin/env python3
"""Check that one Hermes home uses the ``litellm`` provider plugin correctly. Exit 1 on any failure.

Usage: check_home.py HOME
  HOME is "root" (~/.hermes), a profile name under ~/.hermes/profiles/, or a directory path.

Checks:
  - the ``litellm`` provider profile loads from this home,
  - config.yaml has no "custom:litellm" left,
  - every config slot with ``provider: litellm`` (model, fallback_providers, auxiliary.*, moa.*) resolves through
    ``resolve_runtime_provider`` to provider ``litellm`` with a key (the key is never printed),
  - every context_length in the backed-up litellm ``custom_providers`` entry is now in ``model_overrides``.

Run it with ``hermes-runtime-python``: it imports hermes-agent.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import yaml

OLD = "custom:litellm"
NEW = "litellm"
BACKUP_GLOB = "config.yaml.bak-litellm-provider-*"

Json = dict[str, "Json"] | list["Json"] | str | int | float | bool | None


@dataclass(frozen=True)
class Slot:
    path: str
    model: str
    base_url: str | None


@dataclass(frozen=True)
class Finding:
    ok: bool
    message: str


def home_dir(name: str, hermes_root: Path | None = None) -> Path:
    root = hermes_root or Path(os.environ.get("HERMES_ROOT", Path.home() / ".hermes"))
    if name == "root":
        return root
    if "/" in name:
        return Path(name).expanduser()
    return root / "profiles" / name


def litellm_slots(node: Json, path: str = "") -> Iterator[Slot]:
    """Every mapping in the config whose ``provider`` is ``litellm``."""
    if isinstance(node, dict):
        if node.get("provider") == NEW:
            model = node.get("model") or node.get("default") or ""
            base_url = node.get("base_url")
            yield Slot(path or ".", str(model), str(base_url) if base_url else None)
        for key, value in node.items():
            yield from litellm_slots(value, f"{path}.{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from litellm_slots(value, f"{path}[{i}]")


def backed_up_context_lengths(home: Path) -> tuple[Path | None, dict[str, int]]:
    """context_length values from the newest backup that still has a litellm custom_providers entry."""
    for backup in sorted(home.glob(BACKUP_GLOB), reverse=True):
        data = yaml.safe_load(backup.read_text()) or {}
        for entry in data.get("custom_providers") or []:
            if isinstance(entry, dict) and entry.get("name") == NEW:
                models = entry.get("models") or {}
                return backup, {
                    str(m): spec["context_length"]
                    for m, spec in models.items()
                    if isinstance(spec, dict) and isinstance(spec.get("context_length"), int)
                }
    return None, {}


def check_profile() -> Finding:
    from providers import get_provider_profile

    profile = get_provider_profile(NEW)
    name = type(profile).__name__ if profile else "MISSING"
    return Finding(name == "LiteLLMProfile", f"provider profile: {name}")


def check_slot(slot: Slot) -> Finding:
    from hermes_cli.runtime_provider import resolve_runtime_provider

    try:
        runtime = resolve_runtime_provider(requested=NEW, explicit_base_url=slot.base_url, target_model=slot.model)
    except Exception as exc:  # noqa: BLE001 - any resolver failure is a failed check, reported by type and text
        return Finding(False, f"{slot.path} ({slot.model}): resolve failed: {type(exc).__name__}: {exc}")
    provider = runtime.get("provider")
    has_key = bool(runtime.get("api_key"))
    host = urlsplit(str(runtime.get("base_url") or "")).netloc or "?"
    ok = provider == NEW and has_key
    return Finding(ok, f"{slot.path} ({slot.model}): provider={provider} host={host} key={'yes' if has_key else 'NO'}")


def check_overrides(home: Path, config: dict[str, Json]) -> list[Finding]:
    backup, lengths = backed_up_context_lengths(home)
    if backup is None:
        return [Finding(True, "model_overrides: no backup with a litellm custom_providers entry; nothing to compare")]
    section = ((config.get("model_overrides") or {}).get(NEW)) or {}
    findings = []
    for model, length in lengths.items():
        current = (section.get(model) or {}).get("context_window") if isinstance(section, dict) else None
        findings.append(
            Finding(
                current is not None,
                f"model_overrides.{NEW}.{model}.context_window={current} (backup {backup.name}: {length})",
            )
        )
    return findings


def check(home: Path) -> list[Finding]:
    """Run every check against ``home``. HERMES_HOME must already point at it."""
    if Path(os.environ.get("HERMES_HOME", "")).resolve() != home.resolve():
        raise RuntimeError("HERMES_HOME must point at the home under check")
    text = (home / "config.yaml").read_text()
    config = yaml.safe_load(text) or {}
    findings = [check_profile()]
    left = text.count(OLD)
    findings.append(Finding(left == 0, f"'{OLD}' occurrences: {left}"))
    slots = list(litellm_slots(config))
    findings.append(Finding(bool(slots), f"slots with provider {NEW}: {len(slots)}"))
    findings += [check_slot(slot) for slot in slots]
    findings += check_overrides(home, config)
    return findings


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: check_home.py HOME", file=sys.stderr)
        return 2
    home = home_dir(args[0])
    os.environ["HERMES_HOME"] = str(home)
    findings = check(home)
    for f in findings:
        print(f"[check] {'ok  ' if f.ok else 'FAIL'} {f.message}")
    failed = sum(not f.ok for f in findings)
    print(f"[check] {home}: {'PASS' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
