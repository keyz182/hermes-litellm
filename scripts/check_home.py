#!/usr/bin/env python3
"""Check that one Hermes home uses the ``litellm`` provider plugin correctly. Exit 1 on any failure.

Usage: check_home.py HOME
  HOME is "root" (~/.hermes), a profile name under ~/.hermes/profiles/, or a directory path.

Checks:
  - the ``litellm`` provider profile loads from this home,
  - config.yaml has no "custom:litellm" YAML value left (comments are ignored),
  - if ``nous-quota-fallback`` is still enabled, ``fallback.on_usage_window`` must be true,
  - every config slot with ``provider: litellm`` (model, fallback_providers, auxiliary.*, moa.*) resolves through
    ``resolve_runtime_provider`` to provider ``litellm`` with a key (the key is never printed),
  - the plugin's live catalog gives a context size for every non-empty slot model.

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


def _count_value(node: Json, target: str) -> int:
    """Count exact or embedded occurrences of *target* inside parsed YAML strings (ignores comments)."""
    if isinstance(node, str):
        return node.count(target)
    if isinstance(node, dict):
        return sum(_count_value(k, target) + _count_value(v, target) for k, v in node.items())
    if isinstance(node, list):
        return sum(_count_value(item, target) for item in node)
    return 0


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


def check_profile() -> Finding:
    from providers import get_provider_profile

    profile = get_provider_profile(NEW)
    ok = profile is not None and profile.name == NEW
    label = type(profile).__name__ if profile is not None else "MISSING"
    return Finding(ok, f"provider profile: {label}")


def check_usage_window_migration(config: dict[str, Json]) -> list[Finding]:
    plugins = config.get("plugins")
    enabled = plugins.get("enabled") if isinstance(plugins, dict) else None
    if not isinstance(enabled, list) or "nous-quota-fallback" not in enabled:
        return []
    fallback = config.get("fallback")
    on_window = bool(fallback.get("on_usage_window")) if isinstance(fallback, dict) else False
    if on_window:
        return [Finding(True, "fallback.on_usage_window: true (nous-quota-fallback can be disabled)")]
    return [
        Finding(
            False,
            "nous-quota-fallback is enabled without fallback.on_usage_window: true "
            "(Hermes v1.1 blocks usage-window fallback without it; set fallback.on_usage_window: true "
            "and disable nous-quota-fallback)",
        )
    ]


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


def check_context(models: list[str], config: dict[str, Json]) -> list[Finding]:
    """Each non-empty model's context size from the plugin's live catalog; a model_overrides pin is reported too."""
    from providers import get_provider_profile

    unique = sorted({m for m in models if m})
    if not unique:
        return []
    profile = get_provider_profile(NEW)
    if profile is None:
        return [Finding(False, "context: litellm profile missing")]
    overrides = config.get("model_overrides")
    provider_pins = overrides.get(NEW) if isinstance(overrides, dict) else None
    pins = provider_pins if isinstance(provider_pins, dict) else {}

    catalog = sys.modules.get(f"{type(profile).__module__}.catalog")
    if catalog is not None and hasattr(catalog, "refresh"):
        groups = catalog.refresh()
        if groups is None:
            return [Finding(False, "context: /model_group/info failed for this home's key")]
        findings: list[Finding] = []
        for model in unique:
            group = groups.get(model)
            size = group.max_input_tokens if group else None
            entry = pins.get(model)
            pin = entry.get("context_window") if isinstance(entry, dict) else None
            note = f" (pinned {pin} in model_overrides)" if pin is not None else ""
            shown = size if size is not None else "UNKNOWN to the plugin"
            findings.append(Finding(size is not None, f"context {model}: {shown}{note}"))
        return findings

    # Host-isolation path: no in-process catalog module, query through the profile method instead.
    findings = []
    for model in unique:
        try:
            size = profile.live_context_length(model)
        except Exception as exc:  # noqa: BLE001
            findings.append(Finding(False, f"context {model}: lookup failed: {type(exc).__name__}"))
            continue
        entry = pins.get(model)
        pin = entry.get("context_window") if isinstance(entry, dict) else None
        note = f" (pinned {pin} in model_overrides)" if pin is not None else ""
        shown = size if size is not None else "UNKNOWN to the plugin"
        findings.append(Finding(size is not None, f"context {model}: {shown}{note}"))
    return findings


def check(home: Path) -> list[Finding]:
    """Run every check against ``home``. HERMES_HOME must already point at it."""
    if Path(os.environ.get("HERMES_HOME", "")).resolve() != home.resolve():
        raise RuntimeError("HERMES_HOME must point at the home under check")
    text = (home / "config.yaml").read_text()
    config = yaml.safe_load(text) or {}
    if not isinstance(config, dict):
        config = {}
    findings = [check_profile()]
    left = _count_value(config, OLD)
    findings.append(Finding(left == 0, f"'{OLD}' occurrences: {left}"))
    findings += check_usage_window_migration(config)
    slots = list(litellm_slots(config))
    findings.append(Finding(bool(slots), f"slots with provider {NEW}: {len(slots)}"))
    findings += [check_slot(slot) for slot in slots]
    findings += check_context([slot.model for slot in slots], config)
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
