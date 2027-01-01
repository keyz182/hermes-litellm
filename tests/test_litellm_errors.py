"""Every LiteLLM error mapping goes through the real ``classify_api_error`` → ``_profile_verdict`` path.

Live fixtures come from the step-0 probe; the rest are synthetic, in the documented LiteLLM error shape.
"""

from __future__ import annotations

import logging

import httpx
import openai
import pytest
from agent.error_classifier import FailoverReason, classify_api_error

from conftest import Json, Plugin, fixture

PROFILE_LOG = "API error classified by provider profile"


def _api_error(status: int, error: dict[str, Json], *, wrapped: bool) -> openai.APIStatusError:
    full = {"error": error}
    resp = httpx.Response(status, json=full, request=httpx.Request("POST", "https://litellm.test/chat/completions"))
    # The OpenAI SDK unwraps ``{"error": ...}`` before building the exception; cover both shapes.
    return openai.APIStatusError(str(error.get("message")), response=resp, body=full if wrapped else error)


def _from_fixture(name: str) -> tuple[int, dict[str, Json]]:
    doc = fixture(name)
    body = doc["body"]
    assert isinstance(body, dict) and isinstance(body["error"], dict)
    status = doc["status"]
    assert isinstance(status, int)
    return status, body["error"]


def _synthetic(
    status: int,
    message: str,
    etype: str | None = None,
    code: str | None = None,
    **extra: Json,
) -> tuple[int, dict[str, Json]]:
    return status, {"message": message, "type": etype, "param": None, "code": code or str(status), **extra}


CASES: list[tuple[str, tuple[int, dict[str, Json]], FailoverReason, dict[str, bool]]] = [
    (
        "live 422 key budget",
        _from_fixture("err_budget_exceeded"),
        FailoverReason.billing,
        {"should_fallback": True, "retryable": False},
    ),
    (
        "live 403 model not allowed",
        _from_fixture("err_model_access_denied"),
        FailoverReason.model_entitlement,
        {"should_fallback": True, "retryable": False},
    ),
    (
        "live 403 unknown model",
        _from_fixture("err_invalid_model"),
        FailoverReason.model_entitlement,
        {"should_fallback": True, "retryable": False},
    ),
    (
        "per-model budget",
        _synthetic(429, "Budget has been exceeded! Key=x exceeded budget for model=reason", "budget_exceeded"),
        FailoverReason.model_entitlement,
        {"should_fallback": True},
    ),
    (
        "team budget",
        _synthetic(400, "ExceededBudget: Team=t1 over budget. Spend=5.0, Budget=5.0", "budget_exceeded"),
        FailoverReason.billing,
        {"should_fallback": True},
    ),
    (
        "provider budget precedes key billing",
        _synthetic(429, "No deployments available - crossed budget for provider", "budget_exceeded"),
        FailoverReason.upstream_rate_limit,
        {"should_fallback": True},
    ),
    (
        "anthropic-wire litellm_error_type",
        _synthetic(422, "over limit", "invalid_request_error", litellm_error_type="budget_exceeded"),
        FailoverReason.billing,
        {"should_fallback": True, "retryable": False},
    ),
    (
        "dead alias",
        _synthetic(400, "There are no healthy deployments for this model. Received Model Group=agent"),
        FailoverReason.model_not_found,
        {"should_fallback": True, "retryable": False},
    ),
    (
        "invalid model name",
        _synthetic(400, "Invalid model name passed in model=foo", "invalid_request_error"),
        FailoverReason.model_not_found,
        {"should_fallback": True},
    ),
    (
        "key rpm limit",
        _synthetic(
            429, "Rate limit exceeded for api_key: abc. Limit type: requests. Current limit: 1", "throttling_error"
        ),
        FailoverReason.rate_limit,
        {"retryable": True},
    ),
    (
        "upstream 429",
        _synthetic(429, "litellm.RateLimitError: OpenAIException - Rate limit reached for requests"),
        FailoverReason.upstream_rate_limit,
        {"should_fallback": True, "retryable": True},
    ),
    (
        "all in cooldown 429",
        _synthetic(429, "No deployments available for selected model, Try again in 5 seconds"),
        FailoverReason.upstream_rate_limit,
        {"should_fallback": True},
    ),
    (
        "all in cooldown 503",
        _synthetic(503, "No deployments available for selected model, Try again in 5 seconds"),
        FailoverReason.upstream_rate_limit,
        {"should_fallback": True},
    ),
    (
        "context window",
        _synthetic(
            400,
            "litellm.ContextWindowExceededError: AnthropicException - prompt is too long",
            code="context_length_exceeded",
        ),
        FailoverReason.context_overflow,
        {"should_compress": True},
    ),
    (
        "guardrail blocked",
        _synthetic(400, "Violated guardrail policy: pii_block", etype="guardrail_error"),
        FailoverReason.guardrail_blocked,
        {"should_fallback": True, "retryable": False},
    ),
    (
        "content policy blocked",
        _synthetic(400, "litellm.ContentPolicyViolationError: blocked", code="content_policy_violation"),
        FailoverReason.content_policy_blocked,
        {"should_fallback": True, "retryable": False},
    ),
    (
        "blocked key 403",
        _synthetic(403, "Authentication Error: this key is blocked"),
        FailoverReason.auth_permanent,
        {"should_fallback": True, "retryable": False},
    ),
    (
        "auth provider unavailable 503",
        _synthetic(503, "Auth provider unavailable", etype="auth_provider_unavailable"),
        FailoverReason.server_error,
        {"retryable": True},
    ),
    (
        "upstream 5xx",
        _synthetic(500, "litellm.InternalServerError: OpenAIException - upstream connect error"),
        FailoverReason.server_error,
        {"retryable": True},
    ),
    (
        "timeout",
        _synthetic(408, "litellm.Timeout: Connection timed out after 600.0 seconds.", "timeout"),
        FailoverReason.timeout,
        {"retryable": True},
    ),
]


@pytest.mark.parametrize("wrapped", [True, False], ids=["full-body", "sdk-unwrapped"])
@pytest.mark.parametrize(("label", "case", "reason", "flags"), CASES, ids=[c[0] for c in CASES])
def test_mapping_through_profile_verdict(
    plugin: Plugin,
    caplog: pytest.LogCaptureFixture,
    wrapped: bool,
    label: str,
    case: tuple[int, dict[str, Json]],
    reason: FailoverReason,
    flags: dict[str, bool],
) -> None:
    status, error = case
    with caplog.at_level(logging.INFO, logger="agent.error_classifier"):
        verdict = classify_api_error(_api_error(status, error, wrapped=wrapped), provider="litellm", model="reason")
    assert verdict.reason == reason, label
    for flag, expected in flags.items():
        assert getattr(verdict, flag) is expected, f"{label}: {flag}"
    assert PROFILE_LOG in caplog.text, f"{label}: decided by the built-in pipeline, not the profile"


@pytest.mark.parametrize(
    ("message", "expected_scope"),
    [
        ("ExceededBudget: Organization=acme over budget", "organization"),
        ("ExceededBudget: Org=acme over budget", "organization"),
        ("ExceededBudget: Project=p1 over budget", "project"),
        ("ExceededBudget: End_user=u9 over budget", "end_user"),
        ("ExceededBudget: Tag=batch over budget", "tag"),
        ("ExceededBudget: Team=t1 over budget", "team"),
        ("ExceededBudget: User=u1 over budget", "user"),
    ],
)
def test_budget_scopes_ride_in_error_context(plugin: Plugin, message: str, expected_scope: str) -> None:
    status, error = _synthetic(422, message, etype="budget_exceeded")
    verdict = classify_api_error(_api_error(status, error, wrapped=False), provider="litellm", model="reason")
    assert verdict.error_context.get("litellm_budget") == expected_scope


def test_budget_scope_key_from_live_fixture(plugin: Plugin) -> None:
    status, error = _from_fixture("err_budget_exceeded")
    verdict = classify_api_error(_api_error(status, error, wrapped=False), provider="litellm", model="reason")
    assert verdict.error_context.get("litellm_budget") == "key"


@pytest.mark.parametrize("marker", ["ProxyException", "ReadTimeoutException"])
def test_non_upstream_exceptions_are_declined(plugin: Plugin, caplog: pytest.LogCaptureFixture, marker: str) -> None:
    status, error = _synthetic(500, f"litellm.InternalServerError: {marker} - internal error")
    with caplog.at_level(logging.INFO, logger="agent.error_classifier"):
        classify_api_error(_api_error(status, error, wrapped=False), provider="litellm", model="reason")
    assert PROFILE_LOG not in caplog.text


def test_bad_key_is_left_to_the_built_in_pipeline(plugin: Plugin, caplog: pytest.LogCaptureFixture) -> None:
    status, error = _from_fixture("err_deleted_key_chat")
    with caplog.at_level(logging.INFO, logger="agent.error_classifier"):
        classify_api_error(_api_error(status, error, wrapped=False), provider="litellm", model="reason")
    assert PROFILE_LOG not in caplog.text


def test_other_providers_are_untouched(plugin: Plugin, caplog: pytest.LogCaptureFixture) -> None:
    status, error = _from_fixture("err_budget_exceeded")
    with caplog.at_level(logging.INFO, logger="agent.error_classifier"):
        classify_api_error(_api_error(status, error, wrapped=False), provider="openrouter", model="reason")
    assert PROFILE_LOG not in caplog.text
