"""litellm-quota: keep Hermes aware of the quota left on the backend it is using.

On every interactive turn this plugin works out which backend serves the active
model and injects a compact quota summary for it via the ``pre_llm_call`` hook:

* **LiteLLM proxy** — what the calling key has spent against its ``max_budget``
  (``/key/info``) plus per-token pricing for the proxy's model groups
  (``/model_group/info``, reusing the ``litellm`` provider plugin's warm cache
  when available), with the active model listed first.
* **Nous Portal** — subscription usage windows (today / week / month / large
  models) and top-up credits, through Hermes' own
  ``agent.account_usage.nous_credits_lines``.
* **Any other backend** — no quota line.

When the active session route matches a ``fallback_providers`` entry instead of
the configured primary model, a short ``[Fallback active]`` notice is included.
Separately, every backend gets a context-fill line measured from the previous
model call of the session: prompt tokens vs the model's window, and roughly
where Hermes will auto-compress the conversation.

The injected text rides on the current user message at API-call time only
(never the cached system prompt, so prompt caching stays intact).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

logger = logging.getLogger("hermes.plugins.litellm_quota")

Json = dict[str, "Json"] | list["Json"] | str | int | float | bool | None

DEFAULT_BASE = "http://localhost:4000"
DEFAULT_TTL = 60.0
RETRY_FLOOR_SECONDS = 30.0
NOUS_TIMEOUT = 8.0
SKIP_PLATFORMS = frozenset({"cron", "subagent", "kanban", "batch", "webhook"})
LITELLM_PROVIDERS = frozenset({"litellm", "custom:litellm"})
MAX_ROUTES = 512
MAX_PRICED_MODELS = 5

# Hermes' documented compression defaults: windows below 512K compress at >= 75%.
SMALL_WINDOW = 512_000
SMALL_WINDOW_FLOOR = 0.75
DEFAULT_COMPRESSION_THRESHOLD = 0.5


@dataclass
class _CacheEntry:
    ts: float = 0.0
    attempted_at: float | None = None
    text: str | None = None


_lock = threading.Lock()
_cache: dict[tuple[str, str], _CacheEntry] = {}
# (home_key, session_id) -> (model, provider, base_url) of its latest API request.
_routes: dict[tuple[str, str], tuple[str, str, str]] = {}
# (home_key, session_id) -> (model, provider, prompt_tokens, context_length) of its latest call.
_fill: dict[tuple[str, str], tuple[str, str, int, int]] = {}

_BAR_RE = re.compile(r"\[[|\s]*\]")
_SPACE_RE = re.compile(r"\s+")


class _PluginContext(Protocol):
    def register_hook(self, hook_name: str, callback: Callable[..., object]) -> None: ...


def _home_key() -> str:
    try:
        from hermes_constants import hermes_home_key

        return hermes_home_key()
    except ImportError:
        return os.path.realpath(os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes"))


def _read_dotenv_fallback(key: str) -> str | None:
    try:
        base = os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes")
        with open(os.path.join(base, ".env"), encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith(key + "="):
                    value = line.split("=", 1)[1].strip().strip("\"'").strip()
                    if value:
                        return value
    except OSError:
        pass
    return None


def _env(key: str, default: str | None = None) -> str | None:
    """Profile ``.env`` first (scope-aware), then process environment, then *default*."""
    try:
        from hermes_cli.config import get_env_value_prefer_dotenv

        raw = str(get_env_value_prefer_dotenv(key) or "").strip()
        if raw:
            return raw.strip("\"'").strip()
    except ImportError:
        dotenv_val = _read_dotenv_fallback(key)
        if dotenv_val:
            return dotenv_val
    except Exception:  # noqa: BLE001 - a broken resolver must not block a turn
        pass
    env_val = os.environ.get(key)
    if env_val is not None:
        cleaned = env_val.strip().strip("\"'").strip()
        if cleaned:
            return cleaned
    return default


def _ttl_seconds() -> float:
    raw = _env("LITELLM_QUOTA_TTL")
    if raw is None:
        return DEFAULT_TTL
    try:
        value = float(raw)
    except ValueError:
        logger.debug("litellm-quota: invalid LITELLM_QUOTA_TTL=%r; using %.0fs", raw, DEFAULT_TTL)
        return DEFAULT_TTL
    if not math.isfinite(value) or value < 0:
        return DEFAULT_TTL
    return value


def _api_root(url: str | None = None) -> str:
    """Management endpoints live at the proxy root, not under ``/v1``."""
    raw = (url if url is not None else (_env("LITELLM_BASE_URL", DEFAULT_BASE) or DEFAULT_BASE)).rstrip("/")
    return raw[: -len("/v1")] if raw.endswith("/v1") else raw


def _get_json(path: str, *, api_key: str, base: str | None = None, timeout: float = 5.0) -> Json:
    """GET ``{api_root(base)}{path}`` using redirect-safe credentialed URL opener."""
    req = urllib.request.Request(
        f"{_api_root(base)}{path}",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    try:
        from hermes_cli.urllib_security import open_credentialed_url

        opener = open_credentialed_url
    except ImportError:
        opener = urllib.request.urlopen
    with opener(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _host(url: str | None) -> str:
    try:
        return (urlparse(url or "").hostname or "").lower()
    except ValueError:
        return ""


def _num(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _load_config() -> dict[str, object]:
    try:
        from hermes_cli.config import load_config_readonly

        data = load_config_readonly()
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - config read failure fails open
        return {}


def _classify(provider: str | None, base_url: str | None) -> str | None:
    """Map a provider/base_url pair to ``"litellm"``, ``"nous"``, or None for any other backend."""
    prov = (provider or "").strip().lower()
    host = _host(base_url)
    if prov in LITELLM_PROVIDERS or (host and host == _host(_env("LITELLM_BASE_URL", DEFAULT_BASE))):
        return "litellm"
    if prov == "nous" or host == "nousresearch.com" or host.endswith(".nousresearch.com"):
        return "nous"
    return None


def _remember(store: dict[tuple[str, str], tuple], key: tuple[str, str], value: tuple) -> None:
    """Insert into a per-home, per-session store, dropping the oldest entry past MAX_ROUTES."""
    with _lock:
        if key not in store and len(store) >= MAX_ROUTES:
            store.pop(next(iter(store)))
        store[key] = value


def _record_route(
    *, session_id: str = "", model: str = "", provider: str = "", base_url: str = "", **_kw: object
) -> None:
    """``pre_api_request`` observer: remember which backend each session is calling."""
    try:
        if session_id:
            _remember(_routes, (_home_key(), session_id), (model or "", provider or "", base_url or ""))
    except Exception as exc:  # noqa: BLE001
        logger.debug("litellm-quota pre_api_request failed: %s", exc)


def _record_fill(
    *,
    session_id: str = "",
    model: str = "",
    provider: str = "",
    usage: dict[str, object] | None = None,
    context_length: int | None = None,
    **_kw: object,
) -> None:
    """``post_api_request`` observer: remember the session's prompt size and context window."""
    try:
        raw_prompt = (usage or {}).get("prompt_tokens")
        prompt = int(raw_prompt) if isinstance(raw_prompt, (int, float)) and not isinstance(raw_prompt, bool) else 0
        window = (
            int(context_length)
            if isinstance(context_length, (int, float)) and not isinstance(context_length, bool)
            else 0
        )
        if session_id and prompt > 0 and window > 0:
            _remember(_fill, (_home_key(), session_id), (model or "", provider or "", prompt, window))
    except Exception as exc:  # noqa: BLE001
        logger.debug("litellm-quota post_api_request failed: %s", exc)


def _compression_point(model: str, provider: str, window: int) -> int | None:
    """Estimated auto-compression trigger in tokens, or None when compression is disabled."""
    comp = _load_config().get("compression")
    if not isinstance(comp, dict):
        comp = {}
    if comp.get("enabled", True) is False:
        return None
    threshold_raw = _num(comp.get("threshold"))
    pct = threshold_raw if threshold_raw is not None and threshold_raw > 0 else DEFAULT_COMPRESSION_THRESHOLD
    model_thresholds = comp.get("model_thresholds")
    if isinstance(model_thresholds, dict):
        best_len = -1
        for key, value in model_thresholds.items():
            val = _num(value)
            if val is None:
                continue
            scope, sep, sub = str(key).partition(":")
            if sep and scope.strip().lower() != (provider or "").lower():
                continue
            needle = sub if sep else str(key)
            if needle and needle in (model or "") and len(needle) > best_len:
                best_len, pct = len(needle), val
    if window < SMALL_WINDOW:
        pct = max(pct, SMALL_WINDOW_FLOOR)
    point = int(window * pct)
    cap = comp.get("threshold_tokens")
    if isinstance(cap, int) and not isinstance(cap, bool) and 0 < cap < point:
        point = cap
    return min(point, window)


def _k(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.2g}M"
    return f"{tokens / 1000:.0f}k" if tokens >= 1000 else str(tokens)


def _context_line(session_id: str, model: str) -> str | None:
    """Context-fill line from the session's last measured API call, or None without a measurement."""
    if not session_id:
        return None
    with _lock:
        record = _fill.get((_home_key(), session_id))
    if not record or record[0] != model:
        return None
    _model, provider, prompt, window = record
    line = (
        f"[Context fill · measured by Hermes at your last model call, current] "
        f"{_k(prompt)} / {_k(window)} tokens ({prompt / window:.0%} of window)"
    )
    point = _compression_point(model, provider, window)
    if point:
        line += f" · auto-compression at ≈{_k(point)} ({prompt / point:.0%} of the way)"
    return line


def _fallback_line(session_id: str, model: str) -> str | None:
    """Show a short banner when the active route matches a configured fallback instead of primary."""
    if not session_id or not model:
        return None
    with _lock:
        route = _routes.get((_home_key(), session_id))
    if not route or route[0] != model:
        return None
    _route_model, provider, _base = route
    config = _load_config()
    primary = config.get("model")
    if not isinstance(primary, dict):
        return None
    primary_model = str(primary.get("default") or "").strip()
    primary_provider = str(primary.get("provider") or "").strip()
    if not primary_model or not primary_provider:
        return None
    if model == primary_model and provider.strip().lower() == primary_provider.lower():
        return None
    chain = config.get("fallback_providers")
    for entry in chain if isinstance(chain, list) else []:
        if not isinstance(entry, dict):
            continue
        entry_model = str(entry.get("model") or "").strip()
        entry_provider = str(entry.get("provider") or "").strip()
        if entry_model == model and entry_provider.lower() == provider.strip().lower():
            return f"[Fallback active] running on {provider}/{model} (primary: {primary_provider}/{primary_model})"
    return None


def _entry_lists_model(entry: dict[str, object], model: str) -> bool:
    listed = entry.get("models")
    if model == entry.get("model"):
        return True
    return isinstance(listed, (dict, list)) and model in listed


def _config_route(model: str) -> tuple[str, str] | None:
    """``(provider, base_url)`` for *model* from the profile config."""
    if not model:
        return None
    config = _load_config()
    block = config.get("model")
    if isinstance(block, dict) and block.get("default") == model:
        return str(block.get("provider") or ""), str(block.get("base_url") or "")
    chain = config.get("fallback_providers")
    for entry in chain if isinstance(chain, list) else []:
        if isinstance(entry, dict) and entry.get("model") == model and entry.get("provider"):
            return str(entry["provider"]), str(entry.get("base_url") or "")
    providers_map = config.get("providers")
    if isinstance(providers_map, dict):
        for name, entry in providers_map.items():
            if isinstance(entry, dict) and _entry_lists_model(entry, model):
                return f"custom:{name}", str(entry.get("base_url") or entry.get("api") or "")
    custom_list = config.get("custom_providers")
    for entry in custom_list if isinstance(custom_list, list) else []:
        if isinstance(entry, dict) and _entry_lists_model(entry, model):
            return f"custom:{entry.get('name') or ''}", str(entry.get("base_url") or "")
    return None


def _backend_for(session_id: str, model: str) -> str | None:
    if session_id:
        with _lock:
            route = _routes.get((_home_key(), session_id))
        if route and route[0] == model:
            return _classify(route[1], route[2])
    configured = _config_route(model)
    return _classify(*configured) if configured else None


def _fetch_budget() -> str | None:
    """Query ``/key/info`` and build the budget line, or None on failure."""
    token = _env("LITELLM_API_KEY")
    if not token:
        logger.debug("litellm-quota: no LITELLM_API_KEY")
        return None
    data = _get_json("/key/info", api_key=token)
    info = data.get("info") if isinstance(data, dict) else None
    if not isinstance(info, dict):
        return None
    spend = _num(info.get("spend"))
    if spend is None:
        spend = _num(info.get("total_spend")) or 0.0
    alias = str(info.get("key_alias") or info.get("key_name") or "litellm key")
    reset = info.get("budget_reset_at")
    tail = f", resets {reset[:10]}" if isinstance(reset, str) and reset else ""

    budget = _num(info.get("max_budget"))
    if budget is None:
        return f"[LiteLLM quota] {alias}: ${spend:.3f} spent (no budget cap){tail}"

    pct = 100.0 if budget <= 0 else min(100.0, spend / budget * 100.0)
    left = max(0.0, budget - spend)
    return f"[LiteLLM quota] {alias}: ${spend:.3f} / ${budget:.2f} ({pct:.1f}%), ${left:.2f} left{tail}"


def _format_price_entry(name: str, inp: float | None, out: float | None) -> str:
    if inp is not None and out is not None:
        return f"{name}: ${inp * 1e6:.3f} in / ${out * 1e6:.3f} out per 1M tokens"
    return f"{name}: (no pricing)"


def _cached_provider_prices() -> list[tuple[str, float | None, float | None]] | None:
    """Reuse the ``litellm`` provider plugin's warm catalog cache when loaded to avoid duplicate HTTP."""
    try:
        from providers import get_provider_profile

        profile = get_provider_profile("litellm")
        if profile is None:
            return None
        catalog_mod = sys.modules.get(f"{type(profile).__module__}.catalog")
        if catalog_mod is None or not hasattr(catalog_mod, "cached_groups"):
            return None
        groups = catalog_mod.cached_groups()
        if not isinstance(groups, dict) or not groups:
            return None
        return [
            (str(name), _num(getattr(g, "input_cost_per_token", None)), _num(getattr(g, "output_cost_per_token", None)))
            for name, g in groups.items()
        ]
    except Exception:  # noqa: BLE001 - fall back to direct fetch
        return None


def _fetch_pricing(active_model: str = "") -> str | None:
    """Build a per-model pricing line (active model first), reusing the provider cache when warm."""
    rows = _cached_provider_prices()
    if rows is None:
        token = _env("LITELLM_API_KEY")
        if not token:
            logger.debug("litellm-quota: no LITELLM_API_KEY")
            return None
        try:
            data = _get_json("/model_group/info", api_key=token)
        except Exception as exc:  # noqa: BLE001 - fails open: no pricing line, never a failed turn
            logger.debug("litellm-quota: /model_group/info failed: %s", exc)
            return None
        raw_rows = data.get("data") if isinstance(data, dict) else None
        if not isinstance(raw_rows, list) or not raw_rows:
            return None
        rows = [
            (
                str(m.get("model_group", "?")),
                _num(m.get("input_cost_per_token")),
                _num(m.get("output_cost_per_token")),
            )
            for m in raw_rows
            if isinstance(m, dict)
        ]
    if not rows:
        return None
    if active_model:
        rows = sorted(rows, key=lambda item: item[0] != active_model)
    parts = [_format_price_entry(name, inp, out) for name, inp, out in rows[:MAX_PRICED_MODELS]]
    return "  " + " | ".join(parts)


def _fetch_litellm(active_model: str = "") -> str | None:
    """Budget line plus pricing line for the LiteLLM proxy."""
    combined = [line for line in (_fetch_budget(), _fetch_pricing(active_model)) if line]
    return "\n".join(combined) or None


def _fetch_nous(_active_model: str = "") -> str | None:
    """One-line summary of the Nous Portal ``/usage`` block, or None when the fetch failed."""
    from agent.account_usage import nous_credits_lines

    lines = nous_credits_lines(timeout=NOUS_TIMEOUT)
    parts = [_SPACE_RE.sub(" ", _BAR_RE.sub(" ", line)).strip() for line in lines]
    parts = [p for p in parts if p and not p.lower().startswith("top up via")]
    return f"[Nous quota] {' | '.join(parts)}" if parts else None


_FETCHERS: dict[str, Callable[[str], str | None]] = {"litellm": _fetch_litellm, "nous": _fetch_nous}


def _quota_text(session_id: str, model: str) -> str | None:
    """Cached quota line for the active backend, isolated per home with retry floor and stale-on-error."""
    backend = _backend_for(session_id, model)
    if backend is None:
        return None
    cache_key = (_home_key(), backend)
    now = time.monotonic()
    ttl = _ttl_seconds()
    with _lock:
        entry = _cache.setdefault(cache_key, _CacheEntry())
        fresh = entry.text is not None and now - entry.ts <= ttl
        cooling = entry.attempted_at is not None and now - entry.attempted_at < RETRY_FLOOR_SECONDS
        if fresh or cooling:
            return entry.text
        entry.attempted_at = now
        stale = entry.text
    try:
        text = _FETCHERS[backend](model)
    except Exception as exc:  # noqa: BLE001 - keep stale data and respect retry floor
        logger.debug("litellm-quota %s fetch failed: %s", backend, exc)
        return stale
    if not text:
        return stale
    with _lock:
        entry = _cache.setdefault(cache_key, _CacheEntry())
        entry.ts = time.monotonic()
        entry.text = text
    return text


def _pre_llm_call(*, platform: str = "", session_id: str = "", model: str = "", **_kw: object) -> dict[str, str] | None:
    """Return quota line (LiteLLM / Nous only), fallback banner, and context-fill line when available."""
    if (platform or "").lower() in SKIP_PLATFORMS:
        return None
    parts: list[str] = []
    for build in (_quota_text, _fallback_line, _context_line):
        try:
            text = build(session_id or "", model or "")
        except Exception as exc:  # noqa: BLE001
            logger.debug("litellm-quota %s failed: %s", build.__name__, exc)
            text = None
        if text:
            parts.append(text)
    return {"context": "\n".join(parts)} if parts else None


def register(ctx: _PluginContext) -> None:
    ctx.register_hook("pre_api_request", _record_route)
    ctx.register_hook("post_api_request", _record_fill)
    ctx.register_hook("pre_llm_call", _pre_llm_call)
