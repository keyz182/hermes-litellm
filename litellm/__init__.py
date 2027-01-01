"""LiteLLM proxy provider profile (``provider: litellm``).

Install by linking this directory into ``$HERMES_HOME/plugins/model-providers/litellm`` of every
home that routes to LiteLLM (see install.sh). Credentials: ``LITELLM_API_KEY`` (the home's own
virtual key) and optional ``LITELLM_BASE_URL``, read from the home's ``.env`` first.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Protocol
from urllib.parse import quote

from providers import register_provider
from providers.base import ProviderProfile

from . import catalog
from .errors import classify

if TYPE_CHECKING:
    from hermes_sdk.models import AccountUsage, CostBreakdown, UsageCost, UsageWindow

logger = logging.getLogger(__name__)

_CHAT_MODES = frozenset({None, "chat", "responses"})
_MAX_DETAIL_MODELS = 8


class _UsageLike(Protocol):
    @property
    def input_tokens(self) -> int: ...

    @property
    def output_tokens(self) -> int: ...

    @property
    def cache_read_tokens(self) -> int: ...

    @property
    def cache_write_tokens(self) -> int: ...


def _model_ids(payload: catalog.Json) -> list[str] | None:
    rows = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return None
    ids = [str(r["id"]) for r in rows if isinstance(r, dict) and r.get("id")]
    return list(dict.fromkeys(ids))


def _parse_epoch(value: catalog.Json) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _num(value: catalog.Json) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _int_only(value: catalog.Json) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _is_home_target(api_key: str | None, base_url: str | None) -> bool:
    key_ok = not api_key or api_key == catalog.env_value("LITELLM_API_KEY")
    base_ok = not base_url or catalog.api_root(base_url) == catalog.api_root()
    return key_ok and base_ok


def _make_budget_window(
    label: str, spend: float, max_budget: float, reset_at: float | None = None, *, scope: str = "account"
) -> UsageWindow:
    from hermes_sdk.models import UsageWindow

    used = 100.0 if max_budget <= 0 else min(100.0, spend / max_budget * 100.0)
    win_scope = "model" if scope == "model" else "account"
    return UsageWindow(
        label=label,
        used_percent=round(used, 1),
        reset_at=reset_at,
        detail=f"${spend:.4f} spent",
        scope=win_scope,
    )


def _budget_window(info: dict[str, catalog.Json], spend: float) -> list[UsageWindow]:
    max_budget = _num(info.get("max_budget"))
    if max_budget is None:
        return []
    duration = info.get("budget_duration")
    label = f"Budget ${max_budget:.2f}" + (f" / {duration}" if isinstance(duration, str) and duration else "")
    return [_make_budget_window(label, spend, max_budget, _parse_epoch(info.get("budget_reset_at")))]


def _concurrent_windows(info: dict[str, catalog.Json]) -> list[UsageWindow]:
    limits = info.get("budget_limits")
    usage = info.get("budget_limits_usage")
    if not isinstance(limits, dict):
        return []
    usage_map = usage if isinstance(usage, dict) else {}
    windows: list[UsageWindow] = []
    for period, raw_limit in limits.items():
        if not isinstance(period, str) or not period:
            continue
        raw_usage = usage_map.get(period)
        usage_entry = raw_usage if isinstance(raw_usage, dict) else {}
        if isinstance(raw_limit, dict):
            cap = _num(raw_limit.get("max_budget"))
            if cap is None:
                cap = _num(raw_limit.get("budget_limit"))
            spent = _num(raw_limit.get("current_spend"))
            if spent is None:
                spent = _num(usage_entry.get("current_spend"))
            reset_raw = raw_limit.get("reset_at") or raw_limit.get("budget_reset_at") or usage_entry.get("reset_at")
        else:
            cap = _num(raw_limit)
            spent = _num(usage_entry.get("current_spend"))
            reset_raw = usage_entry.get("reset_at") or usage_entry.get("budget_reset_at")
        if cap is None:
            continue
        windows.append(_make_budget_window(f"Budget ${cap:.2f} / {period}", spent or 0.0, cap, _parse_epoch(reset_raw)))
    return windows


def _model_budget_windows(info: dict[str, catalog.Json]) -> list[UsageWindow]:
    caps = info.get("model_max_budget")
    if not isinstance(caps, dict) or not caps:
        return []
    usage_raw = info.get("model_max_budget_usage")
    usage_map = usage_raw if isinstance(usage_raw, dict) else {}
    spend_raw = info.get("model_spend")
    spend_map = spend_raw if isinstance(spend_raw, dict) else {}
    windows: list[UsageWindow] = []
    for model_name, raw_cap in caps.items():
        if not isinstance(model_name, str) or not model_name:
            continue
        period = ""
        if isinstance(raw_cap, dict):
            cap = _num(raw_cap.get("budget_limit"))
            if cap is None:
                cap = _num(raw_cap.get("max_budget"))
            raw_period = raw_cap.get("time_period") or raw_cap.get("budget_duration")
            if isinstance(raw_period, str) and raw_period:
                period = f" / {raw_period}"
        else:
            cap = _num(raw_cap)
        if cap is None:
            continue
        model_usage = usage_map.get(model_name)
        reset_at: float | None = None
        if isinstance(model_usage, dict):
            spent = _num(model_usage.get("current_spend")) or 0.0
            reset_at = _parse_epoch(model_usage.get("budget_reset_at") or model_usage.get("reset_at"))
        else:
            spent = _num(spend_map.get(model_name)) or 0.0
        windows.append(_make_budget_window(f"{model_name} ${cap:.2f}{period}", spent, cap, reset_at, scope="model"))
    return windows


def _team_budget_info(team_id: str, *, api_key: str, base_url: str | None) -> tuple[UsageWindow | None, str | None]:
    try:
        payload = catalog.get_json(f"/team/info?team_id={quote(team_id, safe='')}", api_key=api_key, base=base_url)
    except Exception as exc:  # noqa: BLE001 - optional lookup; degrade cleanly on 401/403
        logger.debug("litellm: /team/info failed: %s", exc)
        return None, None
    team_info = payload.get("team_info") if isinstance(payload, dict) else None
    if not isinstance(team_info, dict):
        return None, None
    alias = team_info.get("team_alias")
    label_name = str(alias) if isinstance(alias, str) and alias else team_id
    cap = _num(team_info.get("max_budget"))
    if cap is None:
        return None, label_name
    spent = _num(team_info.get("spend")) or 0.0
    duration = team_info.get("budget_duration")
    label = f"Team budget ${cap:.2f}" + (f" / {duration}" if isinstance(duration, str) and duration else "")
    return _make_budget_window(label, spent, cap, _parse_epoch(team_info.get("budget_reset_at"))), label_name


def _usage_details(
    info: dict[str, catalog.Json], spend: float, *, has_budget: bool, team_label: str | None = None
) -> tuple[str, ...]:
    lines = [f"Key: {info.get('key_alias') or 'unnamed'}"]
    if team_label:
        lines.append(f"Team: {team_label}")
    spend_line = f"Spend: ${spend:.4f}"
    if not has_budget:
        spend_line += " (no budget cap)"
    lines.append(spend_line)
    soft_budget = _num(info.get("soft_budget"))
    if soft_budget is not None:
        lines.append(f"Soft budget: ${soft_budget:.2f}")
    status = info.get("status")
    if isinstance(status, str) and status and status.lower() != "active":
        lines.append(f"Status: {status}")
    if info.get("blocked") is True:
        lines.append("Blocked: yes")
    expires = info.get("expires")
    if isinstance(expires, str) and expires:
        lines.append(f"Expires: {expires[:10]}")
    limits = [
        f"{name} {value}"
        for name in ("rpm_limit", "tpm_limit", "tpd_limit")
        if (value := _int_only(info.get(name))) is not None
    ]
    if limits:
        lines.append("Limits: " + ", ".join(limits))
    models = info.get("models")
    if isinstance(models, list) and models:
        names = [str(m) for m in models[:_MAX_DETAIL_MODELS]]
        extra = len(models) - len(names)
        suffix = f" (+{extra} more)" if extra > 0 else ""
        lines.append("Models: " + ", ".join(names) + suffix)
    return tuple(lines)


class LiteLLMProfile(ProviderProfile):
    """LiteLLM proxy: key-scoped catalog, capabilities, cache-aware prices and budgets."""

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        """``/v1/models?healthy_only=true`` filtered by ``/model_group/info``; seeds cache for this home."""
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
        groups = catalog.refresh(api_key=key, base=base_url, timeout=timeout, store=_is_home_target(api_key, base_url))
        if groups:
            known = [i for i in ids if i in groups]
            if known:
                # Hide dead aliases, non-chat models, and deployments explicitly marked unhealthy.
                ids = [i for i in known if groups[i].mode in _CHAT_MODES and groups[i].health_status != "unhealthy"]
        return ids

    def get_model_context_length(self, model: str) -> int | None:
        group = catalog.lookup(model)
        return group.max_input_tokens if group else None

    def live_context_length(self, model: str, *, api_key: str = "", base_url: str = "") -> int | None:
        key = api_key or catalog.env_value("LITELLM_API_KEY")
        if not key or not model:
            return None
        groups = catalog.refresh(
            api_key=key, base=base_url or None, store=_is_home_target(api_key or None, base_url or None)
        )
        if not groups:
            return None
        group = groups.get(model.strip())
        return group.max_input_tokens if group else None

    def get_max_tokens(self, model: str | None) -> int | None:
        group = catalog.lookup(model)
        return group.max_output_tokens if group and group.max_output_tokens else self.default_max_tokens

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        group = catalog.lookup(model)
        if group is None:
            return None
        if group.supported_reasoning_efforts:
            return group.supported_reasoning_efforts
        if not group.supports_reasoning and "reasoning_effort" not in group.supported_openai_params:
            return ()
        return None

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: Mapping[str, object] | None = None,
        supports_reasoning: bool = False,
        model: str | None = None,
        **_context: object,
    ) -> tuple[dict[str, object], dict[str, object]]:
        supported = self.supported_reasoning_efforts(model)
        if supported == ():
            return {}, {}
        if isinstance(reasoning_config, Mapping) and reasoning_config.get("enabled", True) is not False:
            effort = reasoning_config.get("effort")
            group = catalog.lookup(model)
            model_supports = supports_reasoning or (
                group is not None and (group.supports_reasoning or "reasoning_effort" in group.supported_openai_params)
            )
            if model_supports and isinstance(effort, str) and effort and effort.lower() != "none":
                from hermes_sdk.models import clamp_effort

                clamped = clamp_effort(effort, supported)
                if clamped:
                    return {}, {"reasoning_effort": clamped}
        return {}, {}

    def build_extra_body(self, *, session_id: str | None = None, **_context: object) -> dict[str, object]:
        if session_id:
            return {"metadata": {"session_id": session_id}}
        return {}

    def default_vision_model(self) -> str | None:
        groups = catalog.cached_groups()
        if not groups:
            return None
        for group in groups.values():
            if group.supports_vision and group.mode in _CHAT_MODES and group.health_status != "unhealthy":
                return group.name
        return None

    def get_usage_cost(self, model: str, usage: _UsageLike) -> UsageCost | None:
        from hermes_sdk.models import format_cost_label

        group = catalog.lookup(model)
        if group is None or group.input_cost_per_token is None or group.output_cost_per_token is None:
            return None
        in_rate = Decimal(str(group.input_cost_per_token))
        out_rate = Decimal(str(group.output_cost_per_token))
        has_cache_read = group.cache_read_cost_per_token is not None
        has_cache_write = group.cache_creation_cost_per_token is not None
        cache_read_rate = Decimal(str(group.cache_read_cost_per_token)) if has_cache_read else in_rate
        cache_write_rate = Decimal(str(group.cache_creation_cost_per_token)) if has_cache_write else in_rate

        input_usd = in_rate * usage.input_tokens
        output_usd = out_rate * usage.output_tokens
        cache_read_usd = cache_read_rate * usage.cache_read_tokens
        cache_write_usd = cache_write_rate * usage.cache_write_tokens
        total = input_usd + output_usd + cache_read_usd + cache_write_usd

        breakdown: CostBreakdown = {}
        if input_usd > 0:
            breakdown["input"] = float(input_usd)
        if output_usd > 0:
            breakdown["output"] = float(output_usd)
        if cache_read_usd > 0:
            breakdown["cache_read"] = float(cache_read_usd)
        if cache_write_usd > 0:
            breakdown["cache_write"] = float(cache_write_usd)

        notes = ["LiteLLM list price from /model_group/info"]
        if (usage.cache_read_tokens > 0 and not has_cache_read) or (
            usage.cache_write_tokens > 0 and not has_cache_write
        ):
            notes.append("Cache token rates unavailable; billed at input list price")
        elif (usage.cache_read_tokens > 0 and has_cache_read) or (usage.cache_write_tokens > 0 and has_cache_write):
            notes.append("Cache token rates from /model/info")

        result: UsageCost = {
            "amount_usd": float(total),
            "status": "estimated",
            "label": format_cost_label(total),
            "notes": tuple(notes),
        }
        if breakdown:
            result["breakdown"] = breakdown
        return result

    def fetch_account_usage(self, *, base_url: str | None = None, api_key: str | None = None) -> AccountUsage | None:
        from hermes_sdk.models import AccountUsage

        key = api_key or catalog.env_value("LITELLM_API_KEY")
        now = time.time()
        if not key:
            return None
        try:
            payload = catalog.get_json("/key/info", api_key=key, base=base_url, timeout=8.0)
        except Exception as exc:  # noqa: BLE001 - shown as "unavailable", never raised into /usage
            return AccountUsage(
                provider="litellm",
                title="LiteLLM key",
                fetched_at=now,
                unavailable_reason=f"/key/info failed: {str(exc)[:120]}",
            )
        info = payload.get("info") if isinstance(payload, dict) else None
        if not isinstance(info, dict):
            return None
        spend = _num(info.get("spend")) or 0.0
        windows = _budget_window(info, spend)
        windows.extend(_concurrent_windows(info))
        windows.extend(_model_budget_windows(info))
        team_label: str | None = None
        if _num(info.get("max_budget")) is None:
            team_id = info.get("team_id")
            if isinstance(team_id, str) and team_id:
                team_win, team_label = _team_budget_info(team_id, api_key=key, base_url=base_url)
                if team_win is not None:
                    windows.append(team_win)
        return AccountUsage(
            provider="litellm",
            title="LiteLLM key",
            fetched_at=now,
            windows=tuple(windows),
            details=_usage_details(info, spend, has_budget=bool(windows), team_label=team_label),
        )


register_provider(
    LiteLLMProfile(
        name="litellm",
        display_name="LiteLLM",
        description="LiteLLM proxy (key-scoped models, capabilities, budget and pricing)",
        env_vars=("LITELLM_API_KEY", "LITELLM_BASE_URL"),
        base_url=catalog.base_url(),
        auth_type="api_key",
        classify_api_error=classify,
    )
)
