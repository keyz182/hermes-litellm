"""Fail over to the fallback chain when the Nous usage window is exhausted.

Core deliberately returns ``should_fallback=False`` for this 402 (agent/error_classifier.py
``_classify_402``: "another model is the user's call"). This plugin makes the opposite choice for
homes that have a ``fallback_providers`` chain. Everything else returns None (no opinion).

The code constant and the display-message helper are imported from core, not copied: if core
renames them, the plugin logs one warning and becomes a no-op instead of matching a stale string.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Protocol, TypedDict

logger = logging.getLogger(__name__)

try:
    from agent.error_classifier import _NOUS_USAGE_WINDOW_402_CODE as _WINDOW_CODE
except ImportError:  # pragma: no cover - exercised only when core renames the constant
    _WINDOW_CODE = None
    logger.warning("nous-quota-fallback: _NOUS_USAGE_WINDOW_402_CODE not found in core; plugin disabled")

_display_message: Callable[[object], str] | None
try:
    from agent.error_classifier import _usage_window_display_message as _display_message
except ImportError:  # pragma: no cover
    _display_message = None


class Verdict(TypedDict, total=False):
    reason: str
    retryable: bool
    should_fallback: bool
    error_context: dict[str, object]


def classify(
    *,
    provider: str | None = None,
    status_code: int | None = None,
    error_code: str | None = None,
    error_body: Mapping[str, object] | None = None,
    model: str | None = None,
    **_unused: object,
) -> Verdict | None:
    """``transform_api_error_classification`` hook (kwargs only)."""
    if _WINDOW_CODE is None or (provider or "").strip().lower() != "nous" or status_code != 402:
        return None
    # The hook gets the raw-case code; core compares a lowercased copy.
    if str(error_code or "").strip().lower() != _WINDOW_CODE:
        return None
    context: dict[str, object] = {"usage_window": True}
    if _display_message is not None and (display := _display_message(error_body or {})):
        context["display_message"] = display
    logger.info("nous-quota-fallback: Nous usage window exhausted on %s; handing over to the fallback chain", model)
    return {"reason": "billing", "retryable": False, "should_fallback": True, "error_context": context}


class PluginContext(Protocol):
    def register_hook(self, hook_name: str, callback: Callable[..., object]) -> None: ...


def register(ctx: PluginContext) -> None:
    ctx.register_hook("transform_api_error_classification", classify)
