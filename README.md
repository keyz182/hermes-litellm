# hermes-litellm

hermes-agent plugins that make a LiteLLM proxy a first-class model provider (compatible with Hermes v1.1+):

- `litellm` provider: key-scoped healthy chat model list, context/output limits, reasoning effort clamping and vision model discovery from `/model_group/info`, cache-aware cost estimates from `/model/info`, session metadata (`metadata.session_id`), rich key/concurrent/model/team budgets for `/usage`, and LiteLLM-aware error classification.
- `litellm-quota` hook: injects LiteLLM/Nous quota, active-model-first pricing, active fallback banner, and context-fill metrics into interactive turns. Safe under Hermes v1's multiplexed single gateway.

> **Hermes v1.1 migration note:** `nous-quota-fallback` has been retired. Hermes v1.1 supports usage-window fallback natively via `config.yaml`:
> ```yaml
> fallback:
>   on_usage_window: true
> ```
> Disable `nous-quota-fallback` in each home where it was enabled. `scripts/check_home.py` flags homes that still have it enabled without `fallback.on_usage_window: true`.

## Configuration

| Env var | Default | Meaning |
|---|---|---|
| `LITELLM_API_KEY` | (required) | Virtual key for the home (read from `$HERMES_HOME/.env` first, then env) |
| `LITELLM_BASE_URL` | `http://localhost:4000` | LiteLLM proxy URL (trailing `/v1` is stripped for management endpoints) |
| `LITELLM_QUOTA_TTL` | `60` | Cache TTL in seconds for `litellm-quota` |

## Install

Link the plugins from a checkout into one or more Hermes homes:

```sh
./install.sh --dry-run --all            # preview auto-discovered homes
./install.sh --all                      # root + all profiles with config.yaml
./install.sh --with-quota root          # also link and enable litellm-quota
./install.sh root worker                # specific homes
```

- Every targeted home gets the `litellm` provider linked into `plugins/model-providers/litellm`.
- Homes targeted with `--with-quota` (or where `litellm-quota` already exists) get `litellm-quota` linked and enabled in `plugins.enabled`. An existing non-symlink directory moves to `~/.hermes/backups/`.
- `config.yaml` is backed up before any change, and each home is checked after install.

To update, pull the checkout. The links pick up the new code; restart `hermes-gateway` for long-running processes.

## Check a home and smoke-test

```sh
hermes-runtime-python scripts/check_home.py worker   # config + live catalog check
./smoke.sh                                           # auto-discover all homes
./smoke.sh root worker                               # specific homes
SMOKE_EXPECT_FALLBACK_PROVIDER=litellm ./smoke.sh    # also assert fallback target provider
```

Run `smoke.sh` after every `hermes update`. It makes two small model calls per home. The exit status is the number of failed homes.

`scripts/migrate_config.py HOME [--apply] [--no-overrides]` moves a home from `custom:litellm` to `litellm`. It shows a diff first and backs up `config.yaml`.

## Run the tests

The tests import hermes-agent itself, so run them with the hermes venv:

```sh
PYTHONPATH=~/.hermes/hermes-agent ~/.hermes/hermes-agent/venv/bin/python -m pytest
```

Only the HTTP calls to the proxy are faked; fixtures live in `tests/fixtures/litellm/`.

## Refresh the fixtures

`scripts/probe_litellm.py` calls the live proxy. It needs a profile virtual key (`PROBE_VKEY`) and the master key (`PROBE_MASTER`) in the environment, plus optional `LITELLM_BASE_URL` (default `http://localhost:4000`). It creates one $0-budget key, probes with it, then deletes it. It never prints a key.
