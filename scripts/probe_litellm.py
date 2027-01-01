#!/usr/bin/env python3
"""Live probe of the LiteLLM proxy (PLAN step 0).

Reads keys from the environment only and never prints them:
  PROBE_VKEY        a profile virtual key (read-only probes + induced errors)
  PROBE_MASTER      the proxy master key (creates and deletes ONE throwaway $0 key)
  LITELLM_BASE_URL  proxy URL (default http://localhost:4000; trailing /v1 is stripped)

Writes sanitised JSON fixtures to tests/fixtures/litellm/ and prints a short summary.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

Json = dict[str, "Json"] | list["Json"] | str | int | float | bool | None

_raw_base = os.environ.get("LITELLM_BASE_URL", "http://localhost:4000").rstrip("/")
BASE = _raw_base[: -len("/v1")] if _raw_base.endswith("/v1") else _raw_base
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "litellm"
KEEP_HEADERS = (
    "retry-after",
    "rate_limit_type",
    "reset_at",
    "x-litellm-version",
    "content-type",
)
SECRET_FIELDS = {"key", "token", "api_key", "user_api_key", "master_key"}
# Full keys and LiteLLM's masked form ("sk-...xxxx" = last 4 chars of a live key).
_SK = re.compile(r"sk-(?:\.\.\.)?[A-Za-z0-9_\-]{4,}")
_HEX = re.compile(r"\b[0-9a-f]{64}\b")
BOGUS_MODEL = "hermes-probe-no-such-model"


@dataclass
class Result:
    status: int
    headers: dict[str, str]
    body: Json
    secrets: list[str] = field(default_factory=list)


def _env_key(name: str) -> str:
    raw = os.environ.get(name, "").strip().strip('"').strip("'")
    if not raw:
        sys.exit(f"missing env {name}")
    return raw


def _scrub(value: Json, secrets: list[str]) -> Json:
    if isinstance(value, dict):
        return {k: ("<redacted>" if k in SECRET_FIELDS and v else _scrub(v, secrets)) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v, secrets) for v in value]
    if isinstance(value, str):
        for s in secrets:
            value = value.replace(s, "<redacted>")
        return _HEX.sub("<hash>", _SK.sub("sk-<redacted>", value))
    return value


def call(method: str, path: str, key: str, payload: Json = None) -> Result:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    req.add_header("Authorization", f"Bearer {key}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            status, headers, raw = resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        status, headers, raw = exc.code, dict(exc.headers), exc.read()
    try:
        body: Json = json.loads(raw)
    except ValueError:
        body = raw.decode(errors="replace")
    kept = {
        k.lower(): v for k, v in headers.items() if k.lower() in KEEP_HEADERS or k.lower().startswith("x-ratelimit")
    }
    return Result(status, kept, body)


def save(name: str, res: Result, secrets: list[str], **meta: str) -> None:
    doc: Json = {"status": res.status, "headers": res.headers, "body": res.body, **meta}
    clean = _scrub(doc, secrets)
    text = json.dumps(clean, indent=2, sort_keys=True)
    for s in secrets:
        if s in text:
            sys.exit(f"refusing to write {name}: secret survived scrub")
    (OUT / f"{name}.json").write_text(text + "\n")
    err = res.body.get("error") if isinstance(res.body, dict) else None
    summary = ""
    if isinstance(err, dict):
        msg = _scrub(str(err.get("message", "")), secrets)
        summary = f" type={err.get('type')} code={err.get('code')} msg={str(msg)[:140]!r}"
    print(f"{name:28} {res.status}{summary}")


def chat(model: str) -> Json:
    return {
        "model": model,
        "max_tokens": 1,
        "messages": [{"role": "user", "content": "hi"}],
    }


def group_names(res: Result) -> list[str]:
    data = res.body.get("data") if isinstance(res.body, dict) else None
    return [str(r.get("model_group")) for r in data or [] if isinstance(r, dict)]


def model_ids(res: Result) -> list[str]:
    data = res.body.get("data") if isinstance(res.body, dict) else None
    return [str(r.get("id")) for r in data or [] if isinstance(r, dict)]


def probe_vkey(vkey: str, secrets: list[str]) -> list[str]:
    groups = call("GET", "/model_group/info", vkey)
    save("model_group_info", groups, secrets)
    model_info = call("GET", "/model/info", vkey)
    if model_info.status == 200:
        save("model_info", model_info, secrets)
    else:
        print(f"{'model_info':28} {model_info.status} (skipped)")
    save("key_info", call("GET", "/key/info", vkey), secrets)
    models = call("GET", "/v1/models", vkey)
    save("models", models, secrets)
    save(
        "models_healthy_only",
        call("GET", "/v1/models?healthy_only=true", vkey),
        secrets,
    )
    save(
        "err_invalid_model",
        call("POST", "/v1/chat/completions", vkey, chat(BOGUS_MODEL)),
        secrets,
        model=BOGUS_MODEL,
    )
    orphans = sorted(set(model_ids(models)) - set(group_names(groups)))
    print(f"aliases in /v1/models but not /model_group/info: {orphans}")
    if orphans:
        res = call("POST", "/v1/chat/completions", vkey, chat(orphans[0]))
        save("err_orphan_alias", res, secrets, model=orphans[0])
    return group_names(groups)


def probe_throwaway(master: str, groups: list[str], secrets: list[str]) -> None:
    if not groups:
        print("no model groups returned; skipping throwaway key probe")
        return
    alias = f"hermes-litellm-probe-{int(time.time())}"
    allowed = "reason" if "reason" in groups else groups[0]
    other = next((g for g in groups if g != allowed), BOGUS_MODEL)
    gen = call(
        "POST",
        "/key/generate",
        master,
        {
            "key_alias": alias,
            "max_budget": 0.0,
            "models": [allowed],
            "duration": "1h",
            "metadata": {"purpose": "hermes-litellm step-0 probe, delete immediately"},
        },
    )
    tkey = gen.body.get("key") if isinstance(gen.body, dict) else None
    if gen.status != 200 or not isinstance(tkey, str):
        print(f"key/generate failed: {gen.status}")
        return
    secrets.append(tkey)
    print(f"throwaway key alias: {alias} (allowed={allowed}, max_budget=0)")
    try:
        save("key_info_budget0", call("GET", "/key/info", tkey), secrets)
        save(
            "err_budget_exceeded",
            call("POST", "/v1/chat/completions", tkey, chat(allowed)),
            secrets,
            model=allowed,
        )
        save(
            "err_model_access_denied",
            call("POST", "/v1/chat/completions", tkey, chat(other)),
            secrets,
            model=other,
        )
    finally:
        dele = call("POST", "/key/delete", master, {"keys": [tkey]})
        print(f"key/delete {alias}: {dele.status}")
    save("err_deleted_key", call("GET", "/key/info", tkey), secrets)
    save(
        "err_deleted_key_chat",
        call("POST", "/v1/chat/completions", tkey, chat(allowed)),
        secrets,
        model=allowed,
    )


def main() -> None:
    vkey, master = _env_key("PROBE_VKEY"), _env_key("PROBE_MASTER")
    secrets = [vkey, master]
    OUT.mkdir(parents=True, exist_ok=True)
    groups = probe_vkey(vkey, secrets)
    probe_throwaway(master, groups, secrets)


if __name__ == "__main__":
    main()
