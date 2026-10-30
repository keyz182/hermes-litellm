# litellm-quota

Injects the remaining quota for the backend that serves the active model into
Hermes' working context on every interactive turn, so the agent can see how
much quota it has left.

## What the model sees

Every turn, appended to the current user message (never the cached system
prompt, so prompt caching is untouched). The line depends on the backend.

LiteLLM proxy:

```
[LiteLLM quota] demo-key: $0.29 / $12.50 (2.3%), $12.21 left, resets 2026-11-01
```

Nous Portal:

```
[Nous quota] Hermes Plus | Today <1% used · resets in 13h | This week <1% used · resets in 6d 13h | ... | Top-up credits: $22.00 | Renews: Nov 27, 2026
```

Any other backend (Anthropic, OpenRouter, and so on): no quota line.

Every backend, from the second model call of a session onwards:

```
[Context fill · measured by Hermes at your last model call, current] 61k / 167k tokens (36% of window) · auto-compression at ≈125k (49% of the way)
```

## How it works

- **Backend detection**: `pre_llm_call` only gets the model name, so a
  `pre_api_request` observer records each session's `provider` and `base_url`.
  The quota hook uses that record while the model matches. Before a session's
  first API request (or just after `/model`), it uses the profile's
  `config.yaml`: the `model` block if the model is the configured default, then
  the model's `fallback_providers` entry, then a `custom_providers` entry that
  lists the model. Otherwise it skips the turn.
  - LiteLLM: provider `litellm` (the provider plugin) or `custom:litellm`, or the
    `LITELLM_BASE_URL` host.
  - Nous: provider `nous`, or a `nousresearch.com` host.
- **LiteLLM**: `pre_llm_call` fetches `/key/info` and `/model_group/info` from
  the proxy.
- **Nous**: uses Hermes' `agent.account_usage.nous_credits_lines` (the `/usage`
  block), condensed to one line. Hermes handles the OAuth token refresh.
- **Context fill**: a `post_api_request` observer records the provider's
  `prompt_tokens` and the model window per session. The compression point is an
  estimate from the `compression` config (`threshold`, `model_thresholds`, the
  75 % floor below 512K windows, `threshold_tokens`). Hermes' real trigger can
  be lower (output-token reservation, summariser window).
- **Cached** per backend for `LITELLM_QUOTA_TTL` (default 60 s), so the
  backends aren't hit on every tool loop; changes appear within a minute.
- **Fails open**: any network/auth/parse error → no context, never blocks a turn.
- **Interactive-only**: skips `cron` / `subagent` / `kanban` / `batch` / `webhook`
  platforms to avoid padding automated jobs.

## Config

| Var | Default | Meaning |
|-----|---------|---------|
| `LITELLM_API_KEY` | (required for LiteLLM) | Proxy virtual key; read from env or `$HERMES_HOME/.env` |
| `LITELLM_BASE_URL` | `https://litellm.example.com` | Proxy base URL; its host also marks LiteLLM models |
| `LITELLM_QUOTA_TTL` | `60` | Fetch cache lifetime, seconds (both backends) |

The LiteLLM key only needs `internal_user_viewer` (its own `/key/info`). Global
spend admin access is not required. The Nous line needs Hermes to be logged in
to Nous Portal (`hermes portal`).

## Install / enable

```bash
hermes plugins enable litellm-quota   # hot-reloads hooks in the running gateway
```

## License

MIT.
