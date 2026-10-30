"""litellm-quota: keep Hermes aware of the quota left on the backend it is using.

On every interactive turn this plugin works out which backend serves the active
model and injects a compact quota summary for it via the ``pre_llm_call`` hook:

* **LiteLLM proxy** — what the calling key has spent against its ``max_budget``
  (``/key/info``) plus per-token pricing for the proxy's model groups
  (``/model_group/info``) — useful for estimating what a long conversation costs.
* **Nous Portal** — subscription usage windows (today / week / month / large
  models) and top-up credits, through Hermes' own
  ``agent.account_usage.nous_credits_lines`` (the same fetch and token refresh
  as ``/usage``).
* **Any other backend** — no quota line.

Separately, every backend gets a context-fill line measured from the previous
model call of the session: prompt tokens vs the model's window, and roughly
where Hermes will auto-compress the conversation.

The quota line rides on the current user message at API-call time only (never
the cached system prompt, so prompt caching stays intact), exactly like the
built-in memory/time-gap hooks.

Design notes
------------
* **Backend detection.** ``pre_llm_call`` only receives ``model``; the
  ``pre_api_request`` hook also receives ``provider`` and ``base_url``. An
  observer on ``pre_api_request`` records the route per session, and
  ``pre_llm_call`` reads it back while the model still matches. Before the first
  API request of a session (or right after a ``/model`` switch) it falls back to
  the profile's ``config.yaml``: the ``model`` block when the model is the
  configured default, else its ``fallback_providers`` entry, else a
  ``custom_providers`` entry that lists the model.
  Otherwise the backend is unknown and the turn gets no quota line.
* **Context fill.** A ``post_api_request`` observer records the provider-reported
  ``prompt_tokens`` and the window (``context_length``) per session. The
  compression point is an estimate from the documented ``compression`` config
  (``threshold`` / ``model_thresholds``, the 75% floor below 512K windows and the
  ``threshold_tokens`` cap); Hermes' own trigger can sit lower (output-token
  reservation, summariser window). No measurement yet (first turn) → no line.
* **Cached fetch.** ``pre_llm_call`` can fire frequently, so each backend is only
  queried once per ``LITELLM_QUOTA_TTL`` (default 60s) and the last line is
  replayed in between. Budget changes are visible within a minute, not per call.
* **Fails open.** Any network/auth/parse error returns no context and logs at
  debug — the turn is never blocked or slowed into failure.
* **No secret on disk / in the plugin.** The LiteLLM token is read from the
  ``LITELLM_API_KEY`` env var (already exported into the gateway process), with a
  fallback read of ``$HERMES_HOME/.env``. The Nous token is Hermes' own OAuth
  state. Nothing is written by this plugin.
* **Interactive-only.** Background platforms (cron, subagent) are skipped so
  automated jobs don't get padded and don't add fetches on every sub-call.

Credential / config
-------------------
Reads, in order of preference:
  LITELLM_API_KEY   — the proxy virtual key (alias "demo-key", role
                      internal_user_viewer). Only needs its own /key/info.
  LITELLM_BASE_URL  — proxy base, default https://litellm.example.com; its
                      host also identifies LiteLLM-backed models
  LITELLM_QUOTA_TTL — cache lifetime in seconds, default 60 (both backends)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.request
from urllib.parse import urlparse

logger = logging.getLogger("hermes.plugins.litellm_quota")

DEFAULT_BASE = "https://litellm.example.com"
DEFAULT_TTL = 60.0
NOUS_TIMEOUT = 8.0
# Background jobs never get the quota/pricing lines (no human to act on it, no
# per-call fetch during subagent loops).
SKIP_PLATFORMS = frozenset({"cron", "subagent", "kanban", "batch", "webhook"})
# Provider ids Hermes reports for the LiteLLM custom provider ("custom:<name>").
LITELLM_PROVIDERS = frozenset({"litellm", "custom:litellm"})
# Bound on remembered session routes; the oldest is dropped past this.
MAX_ROUTES = 512

# Hermes' documented compression defaults: windows below 512K compress at >= 75%.
SMALL_WINDOW = 512_000
SMALL_WINDOW_FLOOR = 0.75
DEFAULT_COMPRESSION_THRESHOLD = 0.5

_cache = {"litellm": {"ts": 0.0, "text": None}, "nous": {"ts": 0.0, "text": None}}
# session_id -> (model, provider, base_url) of its latest API request.
_routes: dict[str, tuple[str, str, str]] = {}
# session_id -> (model, provider, prompt_tokens, context_length) of its latest successful API call.
_fill: dict[str, tuple[str, str, int, int]] = {}

_BAR_RE = re.compile(r"\[[|\s]*\]")
_SPACE_RE = re.compile(r"\s+")


def _env(key: str, default=None) -> str | None:
    """Read an env var, then fall back to $HERMES_HOME/.env (strip quotes)."""
    raw = os.environ.get(key)
    if raw is not None:
        raw = raw.strip()
        if raw:
            return raw.strip('"\'').strip()
    try:
        base = os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes")
        with open(os.path.join(base, ".env"), encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith(key + "="):
                    return line.split("=", 1)[1].strip().strip('"\'').strip()
    except Exception:  # noqa: BLE001
        pass
    return default


def _host(url: str | None) -> str:
    try:
        return (urlparse(url or "").hostname or "").lower()
    except ValueError:
        return ""


def _classify(provider: str | None, base_url: str | None) -> str | None:
    """Map a provider/base_url pair to "litellm", "nous", or None for any other backend."""
    prov = (provider or "").strip().lower()
    host = _host(base_url)
    if prov in LITELLM_PROVIDERS or (host and host == _host(_env("LITELLM_BASE_URL", DEFAULT_BASE))):
        return "litellm"
    if prov == "nous" or host == "nousresearch.com" or host.endswith(".nousresearch.com"):
        return "nous"
    return None


def _remember(store: dict, key: str, value: tuple) -> None:
    """Insert into a per-session store, dropping the oldest entry past MAX_ROUTES."""
    if key not in store and len(store) >= MAX_ROUTES:
        store.pop(next(iter(store)))
    store[key] = value


def _record_route(*, session_id: str = "", model: str = "", provider: str = "",
                  base_url: str = "", **_kw) -> None:
    """pre_api_request observer: remember which backend each session is calling."""
    try:
        if session_id:
            _remember(_routes, session_id, (model or "", provider or "", base_url or ""))
    except Exception as exc:  # noqa: BLE001
        logger.debug("litellm-quota pre_api_request failed: %s", exc)


def _record_fill(*, session_id: str = "", model: str = "", provider: str = "",
                 usage: dict | None = None, context_length: int | None = None, **_kw) -> None:
    """post_api_request observer: remember the session's prompt size and context window."""
    try:
        prompt = int((usage or {}).get("prompt_tokens") or 0)
        window = int(context_length or 0)
        if session_id and prompt > 0 and window > 0:
            _remember(_fill, session_id, (model or "", provider or "", prompt, window))
    except Exception as exc:  # noqa: BLE001
        logger.debug("litellm-quota post_api_request failed: %s", exc)


def _compression_point(model: str, provider: str, window: int) -> int | None:
    """Estimated auto-compression trigger in tokens, or None when compression is disabled."""
    from hermes_cli.config import load_config_readonly

    comp = (load_config_readonly() or {}).get("compression") or {}
    if comp.get("enabled", True) is False:
        return None
    pct = float(comp.get("threshold") or DEFAULT_COMPRESSION_THRESHOLD)
    # model_thresholds: longest key contained in the model wins; "provider:sub" keys only on that provider.
    best_len = -1
    for key, value in (comp.get("model_thresholds") or {}).items():
        scope, sep, sub = str(key).partition(":")
        if sep and scope.strip().lower() != (provider or "").lower():
            continue
        needle = sub if sep else str(key)
        if needle and needle in (model or "") and len(needle) > best_len:
            best_len, pct = len(needle), float(value)
    if window < SMALL_WINDOW:
        pct = max(pct, SMALL_WINDOW_FLOOR)
    point = int(window * pct)
    cap = comp.get("threshold_tokens")
    if isinstance(cap, int) and 0 < cap < point:
        point = cap
    return min(point, window)


def _k(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.2g}M"
    return f"{tokens / 1000:.0f}k" if tokens >= 1000 else str(tokens)


def _context_line(session_id: str, model: str) -> str | None:
    """Context-fill line from the session's last measured API call, or None without a measurement."""
    record = _fill.get(session_id) if session_id else None
    if not record or record[0] != model:
        return None
    _model, provider, prompt, window = record
    line = (f"[Context fill · measured by Hermes at your last model call, current] "
            f"{_k(prompt)} / {_k(window)} tokens ({prompt / window:.0%} of window)")
    point = _compression_point(model, provider, window)
    if point:
        line += f" · auto-compression at ≈{_k(point)} ({prompt / point:.0%} of the way)"
    return line


def _config_route(model: str) -> tuple[str, str] | None:
    """(provider, base_url) for ``model`` from the profile config: the ``model`` block when it is the
    default model, else the first ``fallback_providers`` entry for it, else the first
    ``custom_providers`` entry that lists it."""
    from hermes_cli.config import load_config_readonly

    if not model:
        return None
    config = load_config_readonly() or {}
    block = config.get("model")
    if isinstance(block, dict) and block.get("default") == model:
        return block.get("provider") or "", block.get("base_url") or ""
    # A fallback model (e.g. ``{provider: litellm, model: reason}``) needs no custom_providers entry.
    chain = config.get("fallback_providers")
    for entry in chain if isinstance(chain, list) else []:
        if isinstance(entry, dict) and entry.get("model") == model and entry.get("provider"):
            return str(entry["provider"]), entry.get("base_url") or ""
    for entry in config.get("custom_providers") or []:
        if not isinstance(entry, dict):
            continue
        listed = entry.get("models")
        if model == entry.get("model") or (isinstance(listed, (dict, list)) and model in listed):
            return f"custom:{entry.get('name') or ''}", entry.get("base_url") or ""
    return None


def _backend_for(session_id: str, model: str) -> str | None:
    route = _routes.get(session_id) if session_id else None
    if route and route[0] == model:
        return _classify(route[1], route[2])
    configured = _config_route(model)
    return _classify(*configured) if configured else None


def _fetch_budget() -> str | None:
    """Query /key/info and build the budget line, or None on failure."""
    token = _env("LITELLM_API_KEY")
    if not token:
        logger.debug("litellm-quota: no LITELLM_API_KEY")
        return None
    base = (_env("LITELLM_BASE_URL", DEFAULT_BASE) or DEFAULT_BASE).rstrip("/")
    req = urllib.request.Request(
        f"{base}/key/info",
        headers={"x-api-key": token, "Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode())
    info = (data or {}).get("info") or {}
    spend = float(info.get("spend") or info.get("total_spend") or 0.0)
    alias = info.get("key_alias") or info.get("key_name") or "litellm key"
    reset = info.get("budget_reset_at")

    budget = info.get("max_budget")
    if budget is None:
        tail = f", resets {reset[:10]}" if reset else ""
        return f"[LiteLLM quota] {alias}: ${spend:.3f} spent (no budget cap){tail}"

    budget = float(budget)
    pct = (spend / budget * 100.0) if budget > 0 else 0.0
    left = max(0.0, budget - spend)
    tail = f", resets {reset[:10]}" if reset else ""
    return (
        f"[LiteLLM quota] {alias}: ${spend:.3f} / ${budget:.2f} "
        f"({pct:.1f}%), ${left:.2f} left{tail}"
    )


def _fetch_pricing() -> str | None:
    """Query /model_group/info and build a per-model pricing line, or None on failure."""
    token = _env("LITELLM_API_KEY")
    if not token:
        logger.debug("litellm-quota: no LITELLM_API_KEY")
        return None
    base = (_env("LITELLM_BASE_URL", DEFAULT_BASE) or DEFAULT_BASE).rstrip("/")
    req = urllib.request.Request(
        f"{base}/model_group/info",
        headers={"x-api-key": token, "Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
    except Exception as exc:  # noqa: BLE001 - fails open: no pricing line, never a failed turn
        logger.debug("litellm-quota: /model_group/info failed: %s", exc)
        return None

    models = (data or {}).get("data", []) if isinstance(data, dict) else []
    if not models:
        return None

    # Build a compact per-model pricing line
    parts = []
    for m in models[:5]:  # cap at 5 models to keep it short
        mg = m.get("model_group", "?")
        inp = m.get("input_cost_per_token")
        out = m.get("output_cost_per_token")
        if inp is not None and out is not None:
            parts.append(f"{mg}: ${inp*1e6:.3f} in / ${out*1e6:.3f} out per 1M tokens")
        else:
            parts.append(f"{mg}: (no pricing)")

    return "  " + " | ".join(parts)


def _fetch_litellm() -> str | None:
    """Budget line plus pricing line for the LiteLLM proxy."""
    combined = [line for line in (_fetch_budget(), _fetch_pricing()) if line]
    return "\n".join(combined) or None


def _fetch_nous() -> str | None:
    """One-line summary of the Nous Portal ``/usage`` block, or None when the fetch failed."""
    from agent.account_usage import nous_credits_lines

    # Fails open to [] (not logged in, portal error, timeout).
    lines = nous_credits_lines(timeout=NOUS_TIMEOUT)
    # Drop the ASCII gauge bars and the slash-command hint; collapse the column padding.
    parts = [_SPACE_RE.sub(" ", _BAR_RE.sub(" ", line)).strip() for line in lines]
    parts = [p for p in parts if p and not p.lower().startswith("top up via")]
    return f"[Nous quota] {' | '.join(parts)}" if parts else None


_FETCHERS = {"litellm": _fetch_litellm, "nous": _fetch_nous}


def _quota_text(session_id: str, model: str) -> str | None:
    """The cached quota line for the active backend, refetching when the TTL has expired."""
    backend = _backend_for(session_id, model)
    if backend is None:
        return None
    cache = _cache[backend]
    now = time.monotonic()
    ttl = float(_env("LITELLM_QUOTA_TTL", DEFAULT_TTL))
    if cache["text"] is None or now - cache["ts"] > ttl:
        text = _FETCHERS[backend]()
        if not text:
            return None
        cache["ts"] = now
        cache["text"] = text
    return cache["text"]


def _pre_llm_call(*, platform: str = "", session_id: str = "", model: str = "", **_kw) -> dict | None:
    """Return the quota line (LiteLLM / Nous only) and the context-fill line, when available."""
    if (platform or "").lower() in SKIP_PLATFORMS:
        return None
    parts = []
    for build in (_quota_text, _context_line):
        try:
            text = build(session_id or "", model or "")
        except Exception as exc:  # noqa: BLE001
            logger.debug("litellm-quota %s failed: %s", build.__name__, exc)
            text = None
        if text:
            parts.append(text)
    return {"context": "\n".join(parts)} if parts else None


def register(ctx) -> None:
    ctx.register_hook("pre_api_request", _record_route)
    ctx.register_hook("post_api_request", _record_fill)
    ctx.register_hook("pre_llm_call", _pre_llm_call)
