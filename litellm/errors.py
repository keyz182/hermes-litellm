"""LiteLLM-aware ``classify_api_error`` for the ``litellm`` provider profile.

Keys on the error ``litellm_error_type`` / ``type``, message prefix and upstream
``<Provider>Exception`` marker, never on status alone: LiteLLM overloads 400/401/403/429 and
changed them across versions. Verified live on 1.106.6 (docs/research/step0-probe.md): key budget
is 422 ``budget_exceeded``; an unknown model and a model outside the key's allow-list are both
403 ``key_model_access_denied``.

Returns None to leave a case to the built-in pipeline. Hint flags mirror the built-in verdicts
(agent/error_classifier.py ``_V_*``) so recovery behaves as it would for a native provider.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TypedDict


class Verdict(TypedDict, total=False):
    reason: str
    retryable: bool
    should_compress: bool
    should_rotate_credential: bool
    should_fallback: bool
    error_context: dict[str, str]


# "litellm.RateLimitError: OpenAIException - ..." → upstream provider failed behind a healthy key.
_UPSTREAM_MARKER = re.compile(r"\b([a-z][a-z0-9_]*exception)\b")
_NON_UPSTREAM_EXCEPTIONS = frozenset(
    {
        "proxyexception",
        "budgetexceededexception",
        "authenticationexception",
        "readtimeoutexception",
        "connectexception",
        "sslexception",
        "validationexception",
        "jsondecodeexception",
        "httpexception",
    }
)
_NO_DEPLOYMENT = ("no healthy deployments", "invalid model name")
_KEY_THROTTLE = ("rate limit exceeded for api_key", "rate limit exceeded for team", "limit type:")
_BUDGET_SCOPES = (
    ("organization=", "organization"),
    ("org=", "organization"),
    ("project=", "project"),
    ("end_user=", "end_user"),
    ("tag=", "tag"),
    ("team=", "team"),
    ("user=", "user"),
)


def _error_obj(body: object) -> Mapping[str, object]:
    """The ``error`` object whether the SDK passed the full body or already unwrapped it."""
    if not isinstance(body, Mapping):
        return {}
    inner = body.get("error")
    return inner if isinstance(inner, Mapping) else body


def _status(status_code: int | None, code: str) -> int | None:
    if status_code:
        return status_code
    return int(code) if code.isdigit() else None


def _has_upstream_marker(msg: str) -> bool:
    return any(match.group(1) not in _NON_UPSTREAM_EXCEPTIONS for match in _UPSTREAM_MARKER.finditer(msg))


def _billing(msg: str) -> Verdict:
    if "budget for model" in msg or "exceeded model budget" in msg or "model_max_budget" in msg:
        # A per-model key budget: another model on the same key may still work.
        return {
            "reason": "model_entitlement",
            "retryable": False,
            "should_rotate_credential": True,
            "should_fallback": True,
            "error_context": {"litellm_budget": "model"},
        }
    scope = next((name for marker, name in _BUDGET_SCOPES if marker in msg), "key")
    return {
        "reason": "billing",
        "retryable": False,
        "should_rotate_credential": True,
        "should_fallback": True,
        "error_context": {"litellm_budget": scope},
    }


def _entitlement() -> Verdict:
    return {
        "reason": "model_entitlement",
        "retryable": False,
        "should_rotate_credential": True,
        "should_fallback": True,
    }


def _rate_limit(msg: str, etype: str, has_upstream: bool) -> Verdict | None:
    if etype == "throttling_error" or any(p in msg for p in _KEY_THROTTLE):
        return {"reason": "rate_limit", "should_rotate_credential": True, "should_fallback": True}
    if has_upstream or "no deployments available" in msg:
        return {"reason": "upstream_rate_limit", "should_fallback": True}
    return None


def _by_signal(msg: str, etype: str, code: str) -> Verdict | None:
    """Cases identified by type or message alone, whatever the status."""
    # Provider-level budget exhaustion must win over general budget_exceeded (which means key/team billing).
    if "no deployments available - crossed budget" in msg or "provider budget" in msg:
        return {"reason": "upstream_rate_limit", "should_fallback": True}
    if "no deployments available for selected model" in msg:
        return {"reason": "upstream_rate_limit", "should_fallback": True}
    if etype == "budget_exceeded" or "budget has been exceeded" in msg or "exceededbudget" in msg:
        return _billing(msg)
    if etype.endswith("model_access_denied") or "not allowed to access model due to tags" in msg:
        return _entitlement()
    if "contextwindowexceedederror" in msg or code == "context_length_exceeded":
        return {"reason": "context_overflow", "should_compress": True}
    if "violated guardrail" in msg or etype == "guardrail_error" or code == "guardrail_blocked":
        return {"reason": "guardrail_blocked", "retryable": False, "should_fallback": True}
    if "contentpolicyviolation" in msg or etype == "content_policy_violation" or code == "content_policy_violation":
        return {"reason": "content_policy_blocked", "retryable": False, "should_fallback": True}
    if etype == "auth_provider_unavailable":
        return {"reason": "server_error"}
    if any(p in msg for p in _NO_DEPLOYMENT):
        return {"reason": "model_not_found", "retryable": False, "should_fallback": True}
    return None


def classify(
    error: BaseException,
    *,
    status_code: int | None = None,
    error_code: str | None = None,
    message: str | None = None,
    body: object = None,
    model: str | None = None,
) -> Verdict | None:
    """Profile hook: ``{"reason": <FailoverReason name>, ...hints}`` or None to decline."""
    err = _error_obj(body)
    etype = str(err.get("litellm_error_type") or err.get("type") or "").strip().lower()
    code = str(error_code or err.get("code") or "").strip().lower()
    msg = f"{message or ''} {err.get('message') or ''} {error}".lower()
    status = _status(status_code, code)
    has_upstream = _has_upstream_marker(msg)

    verdict = _by_signal(msg, etype, code)
    if verdict is not None:
        return verdict
    if status == 403 and ("key is blocked" in msg or "token is blocked" in msg or etype == "blocked_key"):
        return {"reason": "auth_permanent", "retryable": False, "should_fallback": True}
    if status == 429:
        return _rate_limit(msg, etype, has_upstream)
    if status == 503 and "auth provider unavailable" in msg:
        return {"reason": "server_error"}
    # No hints on purpose: should_fallback here would make _profile_verdict pin retryable=False
    # (these reasons are outside RETRYABLE_CLIENT_REASONS) and skip the built-in retry-then-fallback.
    if status == 408 or etype == "timeout" or "litellm.timeout" in msg:
        return {"reason": "timeout"}
    if status is not None and status >= 500 and has_upstream:
        return {"reason": "server_error"}
    return None
