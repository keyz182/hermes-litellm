# hermes-litellm

Personal homelab project. Not Employer work: no Jira ticket, no work ticket keys in commits.

Three hermes-agent plugins that make the LiteLLM proxy a first-class provider:

| Part | Kind | Installed into |
|---|---|---|
| `litellm/` | model-provider (ProviderProfile `litellm`) | root + 5 profile homes |
| `nous-quota-fallback/` | general hook plugin (`transform_api_error_classification`) | root + 4 crew homes |
| `litellm-quota` changes | patch to an existing user plugin | root only |

**Read `docs/PLAN.md` first.** It is the approved plan (adversarial review rounds 1+2, verdict PROCEED).
Evidence with file:line citations: `docs/research/`. Review decisions: `docs/review/adversarial-review-ledger.md`.

## Environment

- Target host: `hermes-host`. Run remote commands only via `ssh hermes-host '<cmd>'` (never bare `ssh`, never `BatchMode`).
- hermes source: `hermes-host:/home/user/.hermes/hermes-agent` (upstream NousResearch, @ adec2817ec at planning time; re-check `git rev-parse --short HEAD` — citations may drift). Has unrelated local edits: never touch them.
- IGNORE `hermes-host:/home/user/hermes-agent` — unrelated third-party repo.
- Homes (each a separate HERMES_HOME with its own `plugins/`, `config.yaml`, `.env`): `~/.hermes`, `~/.hermes/profiles/{crew-content,crew-coordinator,crew-verifier,crew-worker,ghhooks}`.
- Existing hook plugin: `~/.hermes/plugins/litellm-quota/` (root home only).
- LiteLLM proxy 1.106.6: `https://litellm.example.com`. Each profile `.env` has `LITELLM_API_KEY` (its own virtual key).
- hermes-gateway runs as a systemd **user** unit on hermes-host.
- Plugin tests: run with the hermes repo venv on hermes-host, using the `HERMES_HOME` + `_clear_provider_caches` pattern (`tests/providers/test_installed_plugin_discovery.py`).

## Rules for this repo

- Never print key values. Source `.env` inside the remote command; print only non-secret fields.
- Back up every config before editing: `config.yaml.bak-litellm-provider-YYYYMMDD`.
- Config changes go canary first (ghhooks), then the other homes. Verify each home with `hermes -z` plus a forced fallback.
- The throwaway $0-budget LiteLLM key for the budget-exceeded probe is approved. Create it, probe, then delete it in the same step. Report its alias, never its value.
- Python: Pydantic/TypedDict/dataclass, no `typing.Any`; `ruff` clean; pytest mocks only the HTTP boundary.
- `classify_api_error` is a dataclass FIELD on ProviderProfile: pass it as a constructor kwarg, never a subclass method.
- Commit messages: conventional commits, no attribution lines.
