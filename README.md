# hermes-litellm

hermes-agent plugins that make a LiteLLM proxy a first-class model provider:

- `litellm` provider: correct provider identity, context window and max output tokens from `/model_group/info`, a model list limited to healthy models, spend and budget from `/key/info`, and LiteLLM-aware error classification.
- `nous-quota-fallback` hook: moves to the configured fallback provider when the Nous daily usage window runs out.

Status: planned. See `docs/PLAN.md`.
