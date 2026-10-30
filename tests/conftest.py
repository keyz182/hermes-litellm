"""Shared fixtures. Run with the hermes-agent venv and the hermes tree on PYTHONPATH (see README).

Plugins load through the real hermes loaders from a temporary HERMES_HOME. Only the HTTP
boundary (``catalog.get_json``) is replaced, and it serves the step-0 fixtures.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import pytest
from providers.base import ProviderProfile

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "litellm"

Json = dict[str, "Json"] | list["Json"] | str | int | float | bool | None


def fixture(name: str) -> dict[str, Json]:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def fixture_body(name: str) -> Json:
    return fixture(name)["body"]


def clear_provider_caches() -> None:
    import providers as pkg

    pkg._REGISTRY.clear()
    pkg._ALIASES.clear()
    pkg._PROVIDER_LIST_CACHE = None
    pkg._discovered = False
    for mod in list(sys.modules):
        if mod.startswith(("plugins.model_providers", "_hermes_user_provider")):
            del sys.modules[mod]


def make_home(root: Path, name: str) -> Path:
    home = root / name
    (home / "plugins" / "model-providers").mkdir(parents=True)
    (home / "plugins" / "model-providers" / "litellm").symlink_to(REPO / "litellm", target_is_directory=True)
    return home


@dataclass
class FakeHttp:
    """Routes ``(api_key, path)`` to a payload or an exception; records every call."""

    routes: dict[tuple[str, str], Json | Exception] = field(default_factory=dict)
    calls: list[tuple[str, str]] = field(default_factory=list)

    def get_json(self, path: str, *, api_key: str, base: str | None = None, timeout: float = 5.0) -> Json:
        self.calls.append((api_key, path))
        result = self.routes.get((api_key, path))
        if result is None:
            raise RuntimeError(f"unrouted {path}")
        if isinstance(result, Exception):
            raise result
        return result


@dataclass
class Plugin:
    profile: ProviderProfile
    catalog: ModuleType
    http: FakeHttp


@pytest.fixture
def use_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str, str], Path]]:
    """Switch the active HERMES_HOME (and its LiteLLM key); creates the home on first use."""
    homes: dict[str, Path] = {}

    def _use(name: str, key: str) -> Path:
        if name not in homes:
            homes[name] = make_home(tmp_path, name)
        monkeypatch.setenv("HERMES_HOME", str(homes[name]))
        monkeypatch.setenv("LITELLM_API_KEY", key)
        monkeypatch.setenv("LITELLM_BASE_URL", "https://litellm.test")
        return homes[name]

    clear_provider_caches()
    yield _use
    clear_provider_caches()


@pytest.fixture
def plugin(use_home: Callable[[str, str], Path], monkeypatch: pytest.MonkeyPatch) -> Plugin:
    """The real ``litellm`` profile loaded from home ``a`` (key ``key-a``), HTTP faked, warming inline."""
    use_home("a", "key-a")
    from providers import get_provider_profile

    profile = get_provider_profile("litellm")
    assert profile is not None, "litellm plugin did not load"
    catalog = sys.modules[f"{type(profile).__module__}.catalog"]
    http = FakeHttp()
    monkeypatch.setattr(catalog, "get_json", http.get_json)
    monkeypatch.setattr(catalog, "spawn", lambda target: target())
    return Plugin(profile=profile, catalog=catalog, http=http)
