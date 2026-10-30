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
    status: int, message: str, etype: str | None = None, code: str | None = None
) -> tuple[int, dict[str, Json]]:
    return status, {"message": message, "type": etype, "param": None, "code": code or str(status)}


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
        "all in cooldown",
        _synthetic(429, "No deployments available for selected model, Try again in 5 seconds"),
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


def test_budget_scope_rides_in_error_context(plugin: Plugin) -> None:
    status, error = _from_fixture("err_budget_exceeded")
    verdict = classify_api_error(_api_error(status, error, wrapped=False), provider="litellm", model="reason")
    assert verdict.error_context.get("litellm_budget") == "key"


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
