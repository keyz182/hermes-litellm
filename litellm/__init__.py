"""LiteLLM proxy provider profile (``provider: litellm``).

Install by linking this directory into ``$HERMES_HOME/plugins/model-providers/litellm`` of every
home that routes to LiteLLM (see install.sh). Credentials: ``LITELLM_API_KEY`` (the home's own
virtual key) and optional ``LITELLM_BASE_URL``, read from the home's ``.env`` first.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING

from providers import register_provider
from providers.base import ProviderProfile

from . import catalog
from .errors import classify

if TYPE_CHECKING:
    from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
    from agent.usage_pricing import CanonicalUsage, CostResult

logger = logging.getLogger(__name__)


def _model_ids(payload: catalog.Json) -> list[str] | None:
    rows = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return None
    ids = [str(r["id"]) for r in rows if isinstance(r, dict) and r.get("id")]
    return list(dict.fromkeys(ids))


def _parse_time(value: catalog.Json) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _num(value: catalog.Json) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def _budget_window(info: dict[str, catalog.Json], spend: float) -> tuple[AccountUsageWindow, ...]:
    from agent.account_usage import AccountUsageWindow

    max_budget = _num(info.get("max_budget"))
    if max_budget is None:
        return ()
    used = 100.0 if max_budget <= 0 else min(100.0, spend / max_budget * 100.0)
    duration = info.get("budget_duration")
    label = f"Budget ${max_budget:.2f}" + (f" / {duration}" if isinstance(duration, str) and duration else "")
    return (
        AccountUsageWindow(
            label=label,
            used_percent=round(used, 1),
            reset_at=_parse_time(info.get("budget_reset_at")),
            detail=f"${spend:.4f} spent",
        ),
    )


def _usage_details(info: dict[str, catalog.Json], spend: float) -> tuple[str, ...]:
    lines = [f"Key: {info.get('key_alias') or 'unnamed'}", f"Spend: ${spend:.4f}"]
    if _num(info.get("max_budget")) is None:
        lines[-1] += " (no budget cap)"
    limits = [f"{name} {info[name]}" for name in ("rpm_limit", "tpm_limit") if isinstance(info.get(name), int)]
    if limits:
        lines.append("Limits: " + ", ".join(limits))
    models = info.get("models")
    if isinstance(models, list) and models:
        lines.append("Models: " + ", ".join(str(m) for m in models))
    return tuple(lines)


class LiteLLMProfile(ProviderProfile):
    """LiteLLM proxy: key-scoped catalog, limits and prices from ``/model_group/info``."""

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        """``/v1/models?healthy_only=true`` ∩ ``/model_group/info``; also seeds the catalog cache."""
        key = api_key or catalog.env_value("LITELLM_API_KEY")
        if not key:
            return None
        try:
            ids = _model_ids(
                catalog.get_json("/v1/models?healthy_only=true", api_key=key, base=base_url, timeout=timeout)
            )
        except Exception as exc:  # noqa: BLE001 - callers fall back to the static list on None
            logger.debug("litellm: model list fetch failed: %s", exc)
            return None
        if not ids:
            return None
        groups = catalog.refresh(api_key=key, base=base_url)
        if groups:
            # A model with no group has no deployment behind it (dead alias): hide it.
            ids = [i for i in ids if i in groups] or ids
        return ids

    def get_model_context_length(self, model: str) -> int | None:
        group = catalog.lookup(model)
        return group.max_input_tokens if group else None

    def get_max_tokens(self, model: str | None) -> int | None:
        group = catalog.lookup(model)
        return group.max_output_tokens if group and group.max_output_tokens else self.default_max_tokens

    def get_usage_cost(self, model: str, usage: CanonicalUsage) -> CostResult | None:
        from agent.usage_pricing import CostResult, format_cost_label

        group = catalog.lookup(model)
        if group is None or group.input_cost_per_token is None or group.output_cost_per_token is None:
            return None
        # /model_group/info has no cache prices: cached prompt tokens are billed at the input price.
        amount = (
            Decimal(str(group.input_cost_per_token)) * usage.prompt_tokens
            + Decimal(str(group.output_cost_per_token)) * usage.output_tokens
        )
        return CostResult(
            amount_usd=amount,
            status="estimated",
            source="provider_models_api",
            label=format_cost_label(amount),
            notes=("LiteLLM list price from /model_group/info",),
        )

    def fetch_account_usage(
        self, *, base_url: str | None = None, api_key: str | None = None
    ) -> AccountUsageSnapshot | None:
        from agent.account_usage import AccountUsageSnapshot

        key = api_key or catalog.env_value("LITELLM_API_KEY")
        now = datetime.now(UTC)
        if not key:
            return None
        try:
            payload = catalog.get_json("/key/info", api_key=key, base=base_url, timeout=8.0)
        except Exception as exc:  # noqa: BLE001 - shown as "unavailable", never raised into /usage
            return AccountUsageSnapshot(
                provider="litellm",
                source="key_info",
                fetched_at=now,
                title="LiteLLM key",
                unavailable_reason=f"/key/info failed: {str(exc)[:120]}",
            )
        info = payload.get("info") if isinstance(payload, dict) else None
        if not isinstance(info, dict):
            return None
        spend = _num(info.get("spend")) or 0.0
        return AccountUsageSnapshot(
            provider="litellm",
            source="key_info",
            fetched_at=now,
            title="LiteLLM key",
            windows=_budget_window(info, spend),
            details=_usage_details(info, spend),
        )


register_provider(
    LiteLLMProfile(
        name="litellm",
        display_name="LiteLLM",
        description="LiteLLM proxy (key-scoped models, budget and pricing)",
        env_vars=("LITELLM_API_KEY", "LITELLM_BASE_URL"),
        base_url=catalog.base_url(),
        auth_type="api_key",
        classify_api_error=classify,
    )
)
