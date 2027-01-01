# hermes-litellm

Personal homelab project. Not Employer work: no Jira ticket, no work ticket keys in commits.

Two hermes-agent plugins that make a LiteLLM proxy a first-class provider (Hermes v1.1+):

| Part | Kind | Installed into |
|---|---|---|
| `litellm/` | model-provider (`ProviderProfile` `litellm`) | any home via `install.sh` |
| `litellm-quota/` | general hook plugin (`pre_api_request`, `post_api_request`, `pre_llm_call`) | opted-in homes via `install.sh --with-quota` |

> `nous-quota-fallback/` was retired in favour of Hermes v1.1's native `fallback.on_usage_window: true` (`agent/turn_recovery.py`).

Historical design & review records live in `docs/PLAN.md`, `docs/research/`, and `docs/review/adversarial-review-ledger.md`.

## Environment

- Target host: `hermes-host`. Run remote commands only via `ssh hermes-host '<cmd>'` (never bare `ssh`, never `BatchMode`).
- hermes source: `hermes-host:/home/user/.hermes/hermes-agent` (Hermes v1.1.x canary). Has unrelated local edits: never touch them.
- IGNORE `hermes-host:/home/user/hermes-agent` — unrelated third-party repo.
- `hermes-gateway` runs as a systemd **user** unit on hermes-host.
- Plugin tests: run with the hermes repo venv on hermes-host, using the `HERMES_HOME` + `_clear_provider_caches` pattern.

## Rules for this repo

- Never print key values. Source `.env` inside the remote command; print only non-secret fields.
- Back up every config before editing: `config.yaml.bak-litellm-provider-YYYYMMDD`.
- Config changes go canary first, then the other homes. Verify each home with `hermes -z` plus a forced fallback.
- Python: Pydantic/TypedDict/dataclass, no `typing.Any`; `ruff check` and `ruff format` clean; pytest mocks only the HTTP boundary.
- Use public `hermes_sdk.models` types in plugin code (`AccountUsage`, `UsageWindow`, `UsageCost`, `CostBreakdown`, `clamp_effort`, `format_cost_label`) so `hermes plugins validate` has zero private-import warnings.
- `classify_api_error` is a dataclass FIELD on `ProviderProfile`: pass it as a constructor kwarg, never a subclass method.
- Commit messages: conventional commits, no attribution lines.
