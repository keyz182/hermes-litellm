# hermes-litellm

hermes-agent plugins that make a LiteLLM proxy a first-class model provider:

- `litellm` provider: correct provider identity, context window and max output tokens from `/model_group/info`, a model list limited to healthy models, spend and budget from `/key/info`, and LiteLLM-aware error classification.
- `nous-quota-fallback` hook: moves to the configured fallback provider when the Nous daily usage window runs out.

Status: built and tested; canary live on the ghhooks profile. See `docs/PLAN.md`.

## Install

The plugins run from a checkout on the hermes host (`~/code/hermes-litellm` on hermes-host). `install.sh` links them into each Hermes home:

```sh
./install.sh --dry-run ghhooks      # show what would change
./install.sh root crew-worker       # root, or any profile name
```

- Every home gets the `litellm` provider.
- `root` and `crew-*` also get `nous-quota-fallback`, enabled in `plugins.enabled`.
- `root` also gets `litellm-quota`. The old directory moves to `~/.hermes/backups/`.
- `config.yaml` is backed up before any change, and each home is checked after install.

To update, pull the checkout. The links pick up the new code; restart `hermes-gateway` for long-running processes.

## Run the tests

The tests import hermes-agent itself, so run them with the hermes venv on the hermes host:

```sh
PYTHONPATH=~/.hermes/hermes-agent ~/.hermes/hermes-agent/venv/bin/python -m pytest
```

Only the HTTP call to the proxy is faked. It serves the recorded responses in `tests/fixtures/litellm/`.

## Refresh the fixtures

`scripts/probe_litellm.py` calls the live proxy. It needs a profile virtual key (`PROBE_VKEY`) and the master key (`PROBE_MASTER`) in the environment. It creates one $0-budget key, probes with it, then deletes it. It never prints a key.
