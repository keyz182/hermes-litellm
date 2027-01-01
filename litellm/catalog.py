"""Per-home cache of the LiteLLM proxy's ``/model_group/info`` (enriched with ``/model/info``).

Each Hermes home has its own virtual key, so its own model set, capabilities and prices. State is
keyed by ``hermes_constants.hermes_home_key()``. Lookups never make a network call: a cold or
expired cache returns what it has (or None) and starts one background refresh. A failed refresh
keeps the last good data.
"""

from __future__ import annotations

import contextvars
import json
import logging
import math
import os
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, replace

Json = dict[str, "Json"] | list["Json"] | str | int | float | bool | None

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://localhost:4000"
TTL_SECONDS = 600.0
TIMEOUT_SECONDS = 5.0
RETRY_FLOOR_SECONDS = 30.0  # a failing proxy gets at most one background attempt per floor


@dataclass(frozen=True)
class ModelGroup:
    name: str
    max_input_tokens: int | None
    max_output_tokens: int | None
    input_cost_per_token: float | None
    output_cost_per_token: float | None
    cache_read_cost_per_token: float | None = None
    cache_creation_cost_per_token: float | None = None
    mode: str | None = None
    health_status: str | None = None
    supports_vision: bool = False
    supports_reasoning: bool = False
    supported_reasoning_efforts: tuple[str, ...] | None = None
    supported_openai_params: frozenset[str] = frozenset()
    providers: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelEnrichment:
    cache_read_cost_per_token: float | None = None
    cache_creation_cost_per_token: float | None = None
    max_tokens: int | None = None


@dataclass
class _HomeState:
    groups: dict[str, ModelGroup] | None = None
    fetched_at: float = 0.0
    attempted_at: float | None = None
    warming: bool = False


_lock = threading.Lock()
_states: dict[str, _HomeState] = {}


def _state() -> _HomeState:
    from hermes_constants import hermes_home_key

    key = hermes_home_key()
    with _lock:
        return _states.setdefault(key, _HomeState())


def env_value(name: str) -> str:
    """Profile ``.env`` first (scope-aware), then the process environment."""
    try:
        from hermes_cli.config import get_env_value_prefer_dotenv
    except ImportError:
        get_env_value_prefer_dotenv = None
    for resolve in filter(None, (get_env_value_prefer_dotenv, os.environ.get)):
        try:
            value = str(resolve(name) or "").strip()
        except Exception:  # noqa: BLE001 - a broken resolver must not break provider lookup
            value = ""
        if value:
            return value
    return ""


def base_url() -> str:
    return (env_value("LITELLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")


def api_root(url: str | None = None) -> str:
    """Management endpoints live at the proxy root, not under ``/v1``."""
    root = (url or base_url()).rstrip("/")
    return root[: -len("/v1")] if root.endswith("/v1") else root


def get_json(path: str, *, api_key: str, base: str | None = None, timeout: float = TIMEOUT_SECONDS) -> Json:
    """GET ``{root}{path}`` with Bearer auth. Raises on transport or HTTP error."""
    from hermes_cli.urllib_security import open_credentialed_url

    req = urllib.request.Request(api_root(base) + path)
    req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Accept", "application/json")
    with open_credentialed_url(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _as_int(value: Json) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return int(value)


def _as_float(value: Json) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _as_bool(value: Json) -> bool:
    return value is True


def _as_str_tuple(value: Json, *, lower: bool = False) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    items: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned:
            items.append(cleaned.lower() if lower else cleaned)
    return tuple(items)


def _as_lower_str(value: Json) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    return cleaned or None


def parse_groups(payload: Json) -> dict[str, ModelGroup] | None:
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return None
    groups: dict[str, ModelGroup] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("model_group"), str):
            continue
        name = str(row["model_group"])
        efforts = _as_str_tuple(row.get("supported_reasoning_efforts"), lower=True)
        groups[name] = ModelGroup(
            name=name,
            max_input_tokens=_as_int(row.get("max_input_tokens")),
            max_output_tokens=_as_int(row.get("max_output_tokens")),
            input_cost_per_token=_as_float(row.get("input_cost_per_token")),
            output_cost_per_token=_as_float(row.get("output_cost_per_token")),
            cache_read_cost_per_token=_as_float(row.get("cache_read_input_token_cost")),
            cache_creation_cost_per_token=_as_float(row.get("cache_creation_input_token_cost")),
            mode=_as_lower_str(row.get("mode")),
            health_status=_as_lower_str(row.get("health_status")),
            supports_vision=_as_bool(row.get("supports_vision")),
            supports_reasoning=_as_bool(row.get("supports_reasoning")),
            supported_reasoning_efforts=efforts or None,
            supported_openai_params=frozenset(_as_str_tuple(row.get("supported_openai_params"), lower=True)),
            providers=_as_str_tuple(row.get("providers")),
        )
    return groups


def parse_model_info_enrichment(payload: Json) -> dict[str, ModelEnrichment]:
    """Extract per-group cache token costs and fallback ``max_tokens`` from ``/model/info``."""
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return {}
    enrichment: dict[str, ModelEnrichment] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("model_name")
        model_info = row.get("model_info")
        if not isinstance(name, str) or not name or not isinstance(model_info, dict):
            continue
        prev = enrichment.get(name, ModelEnrichment())
        cache_read = (
            prev.cache_read_cost_per_token
            if prev.cache_read_cost_per_token is not None
            else _as_float(model_info.get("cache_read_input_token_cost"))
        )
        cache_write = (
            prev.cache_creation_cost_per_token
            if prev.cache_creation_cost_per_token is not None
            else _as_float(model_info.get("cache_creation_input_token_cost"))
        )
        max_tokens = prev.max_tokens if prev.max_tokens is not None else _as_int(model_info.get("max_tokens"))
        enrichment[name] = ModelEnrichment(
            cache_read_cost_per_token=cache_read,
            cache_creation_cost_per_token=cache_write,
            max_tokens=max_tokens,
        )
    return enrichment


def _merge_enrichment(groups: dict[str, ModelGroup], enrichment: dict[str, ModelEnrichment]) -> dict[str, ModelGroup]:
    if not enrichment:
        return groups
    merged: dict[str, ModelGroup] = {}
    for name, group in groups.items():
        extra = enrichment.get(name)
        if extra is None:
            merged[name] = group
            continue
        merged[name] = replace(
            group,
            max_output_tokens=group.max_output_tokens if group.max_output_tokens is not None else extra.max_tokens,
            cache_read_cost_per_token=(
                group.cache_read_cost_per_token
                if group.cache_read_cost_per_token is not None
                else extra.cache_read_cost_per_token
            ),
            cache_creation_cost_per_token=(
                group.cache_creation_cost_per_token
                if group.cache_creation_cost_per_token is not None
                else extra.cache_creation_cost_per_token
            ),
        )
    return merged


def refresh(
    *,
    api_key: str | None = None,
    base: str | None = None,
    timeout: float = TIMEOUT_SECONDS,
    store: bool = True,
) -> dict[str, ModelGroup] | None:
    """Fetch this home's groups (plus best-effort ``/model/info`` enrichment).

    Returns None (leaving the cache untouched) on failure. When *store* is False, the fetched
    groups are returned without mutating the current home's cache.
    """
    key = api_key or env_value("LITELLM_API_KEY")
    if not key:
        return None
    try:
        groups = parse_groups(get_json("/model_group/info", api_key=key, base=base, timeout=timeout))
    except Exception as exc:  # noqa: BLE001 - stale-on-error: keep the last good data
        logger.debug("litellm: /model_group/info refresh failed: %s", exc)
        return None
    if groups is None:
        return None
    try:
        info_payload = get_json("/model/info", api_key=key, base=base, timeout=min(timeout, TIMEOUT_SECONDS))
        groups = _merge_enrichment(groups, parse_model_info_enrichment(info_payload))
    except Exception as exc:  # noqa: BLE001 - /model/info is best-effort enrichment
        logger.debug("litellm: /model/info enrichment failed: %s", exc)
    if store:
        state = _state()
        with _lock:
            state.groups = groups
            state.fetched_at = time.monotonic()
    return groups


def spawn(target: Callable[[], None]) -> None:
    """Run *target* on a daemon thread that keeps the caller's home/secret-scope ContextVars."""
    ctx = contextvars.copy_context()
    threading.Thread(target=ctx.run, args=(target,), name="litellm-catalog-warm", daemon=True).start()


def warm_async() -> None:
    """Start at most one background refresh per home, and not more often than the retry floor."""
    state = _state()
    now = time.monotonic()
    with _lock:
        recent = state.attempted_at is not None and now - state.attempted_at < RETRY_FLOOR_SECONDS
        if state.warming or recent:
            return
        state.warming = True
        state.attempted_at = now

    def _run() -> None:
        try:
            refresh()
        finally:
            with _lock:
                state.warming = False

    try:
        spawn(_run)
    except Exception as exc:  # noqa: BLE001 - warming is best effort
        logger.debug("litellm: catalog warmer failed to start: %s", exc)
        with _lock:
            state.warming = False


def cached_groups() -> dict[str, ModelGroup] | None:
    """Snapshot of cached groups for this home. Never blocks on HTTP; warms when cold or expired."""
    state = _state()
    with _lock:
        groups, fetched_at = state.groups, state.fetched_at
    if groups is None or time.monotonic() - fetched_at >= TTL_SECONDS:
        warm_async()
    return dict(groups) if groups is not None else None


def lookup(model: str | None) -> ModelGroup | None:
    """Cached group for *model*. Never blocks on HTTP; warms when cold or expired."""
    groups = cached_groups()
    if not groups or not model:
        return None
    return groups.get(model.strip())


def cached_names() -> set[str] | None:
    state = _state()
    with _lock:
        return set(state.groups) if state.groups is not None else None
