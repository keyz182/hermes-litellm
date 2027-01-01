# litellm-quota

Injects the remaining quota for the backend that serves the active model into
Hermes' working context on every interactive turn, so the agent can see how
much quota it has left.

## What the model sees

Every turn, appended to the current user message (never the cached system
prompt, so prompt caching is untouched). The line depends on the backend.

LiteLLM proxy:

```
[LiteLLM quota] my-key: $0.29 / $12.50 (2.3%), $12.21 left, resets 2026-11-01
  active-model: $0.140 in / $0.420 out per 1M tokens | ...
```

Nous Portal:

```
[Nous quota] Hermes Plus | Today <1% used · resets in 13h | This week <1% used · resets in 6d 13h | ... | Top-up credits: $22.00 | Renews: Nov 27, 2026
```

When a session is routed onto a configured `fallback_providers` entry instead of
the configured primary model:

```
[Fallback active] running on litellm/reason (primary: nous/deepseek/deepseek-v4.1-flash-1017)
```

Every backend, from the second model call of a session onwards:

```
[Context fill · measured by Hermes at your last model call, current] 61k / 167k tokens (36% of window) · auto-compression at ≈125k (49% of the way)
```

## How it works

- **Backend detection**: `pre_llm_call` only gets the model name, so a
  `pre_api_request` observer records each session's `provider` and `base_url`.
  Before a session's first API request (or just after `/model`), it falls back
  to the profile's `config.yaml`: the `model` block, `fallback_providers`,
  `providers`, and legacy `custom_providers`.
  - LiteLLM: provider `litellm` or `custom:litellm`, or the `LITELLM_BASE_URL`
    host. Trailing `/v1` is stripped for management endpoints.
  - Nous: provider `nous`, or a `nousresearch.com` host.
- **LiteLLM**: fetches `/key/info` and reuses the `litellm` provider plugin's
  warm catalog cache when available (falling back to `/model_group/info`). The
  active model's pricing is always shown first (up to 5 models).
- **Nous**: uses Hermes' `agent.account_usage.nous_credits_lines` (the `/usage`
  block), condensed to one line.
- **Multi-profile & thread safety**: caches, routes, and context-fill records
  are keyed by `hermes_home_key()` and protected by a `threading.Lock`, safe for
  Hermes v1's multiplexed single gateway.
- **Cached & resilient**: cached per home and backend for `LITELLM_QUOTA_TTL`
  (default 60 s). Failed fetches keep the last good line (stale-on-error) and
  respect a 30 s retry floor so a down proxy does not stall every turn.
- **Interactive-only**: skips `cron` / `subagent` / `kanban` / `batch` / `webhook`
  platforms.

## Config (`requires_env`)

| Var | Default | Meaning |
|-----|---------|---------|
| `LITELLM_API_KEY` | (required for LiteLLM) | Proxy virtual key; read from `$HERMES_HOME/.env` first, then env |
| `LITELLM_BASE_URL` | `http://localhost:4000` | Proxy base URL; its host also marks LiteLLM models |
| `LITELLM_QUOTA_TTL` | `60` | Fetch cache lifetime, seconds (both backends) |

## Install / enable

```bash
./install.sh --with-quota root
# or:
hermes plugins enable litellm-quota
```

## License

MIT.
