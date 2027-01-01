#!/usr/bin/env bash
# Smoke-test the hermes-litellm plugins in each Hermes home. Run it after every `hermes update`.
#
# Usage: smoke.sh [HOME...]
#   HOME is "root" (~/.hermes) or a profile name under ~/.hermes/profiles/.
#   Default: auto-discover root (if config.yaml exists) and every profile with a config.yaml.
#
# Optional env:
#   SMOKE_BOGUS_MODEL              model id forced to fail (default: hermes-bogus-model)
#   SMOKE_TIMEOUT                  per-call timeout seconds (default: 240)
#   SMOKE_EXPECT_FALLBACK_PROVIDER if set, require "($SMOKE_EXPECT_FALLBACK_PROVIDER)" on the fallback log line
#
# For each home:
#   1. scripts/check_home.py: provider loads, no custom:litellm, every litellm slot resolves with a key,
#      the live catalog gives a context size for every slot model.
#   2. `hermes -z` answers.
#   3. Forced fallback: `hermes -z -m <bogus model>` answers, and the agent log shows the fallback activated.
# Exit status: the number of failed homes (0 = all good). Each home costs two small model calls.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HERMES_ROOT="${HERMES_ROOT:-$HOME/.hermes}"
HERMES_BIN="${HERMES_BIN:-$HOME/.local/bin/hermes}"
RUNTIME_PY="${RUNTIME_PY:-$HOME/.local/bin/hermes-runtime-python}"
BOGUS="${SMOKE_BOGUS_MODEL:-hermes-bogus-model}"
CALL_TIMEOUT="${SMOKE_TIMEOUT:-240}"
EXPECT_PROVIDER="${SMOKE_EXPECT_FALLBACK_PROVIDER:-}"

log() { printf '[smoke] %s\n' "$*"; }

home_dir() {
  case "$1" in
  root) printf '%s\n' "$HERMES_ROOT" ;;
  *) printf '%s/profiles/%s\n' "$HERMES_ROOT" "$1" ;;
  esac
}

discover_homes() {
  local d
  if [[ -f "$HERMES_ROOT/config.yaml" ]]; then
    printf '%s\n' root
  fi
  if [[ -d "$HERMES_ROOT/profiles" ]]; then
    for d in "$HERMES_ROOT"/profiles/*; do
      [[ -d "$d" && -f "$d/config.yaml" ]] && basename "$d"
    done
  fi
}

log_lines() {
  if [[ -f "$1" ]]; then wc -l <"$1"; else echo 0; fi
}

ask() {
  HERMES_HOME="$1" timeout "$CALL_TIMEOUT" "$HERMES_BIN" -z "Reply with exactly: pong" "${@:2}" 2>&1
}

fallback_logged() {
  local agent_log="$1" start="$2" matches
  [[ -f "$agent_log" ]] || return 1
  matches="$(tail -n +"$((start + 1))" "$agent_log" | grep -F "Fallback activated: $BOGUS" || true)"
  [[ -n "$matches" ]] || return 1
  if [[ -n "$EXPECT_PROVIDER" ]]; then
    printf '%s\n' "$matches" | grep -qF "($EXPECT_PROVIDER)"
  else
    return 0
  fi
}

# smoke_home NAME: prints one line per check; returns 1 if any check failed.
smoke_home() {
  local name="$1" dir agent_log start out failed=0
  dir="$(home_dir "$name")"
  [[ -d "$dir" ]] || {
    log "$name: FAIL no such home $dir"
    return 1
  }
  agent_log="$dir/logs/agent.log"

  if out="$(HERMES_HOME="$dir" "$RUNTIME_PY" "$REPO/scripts/check_home.py" "$dir" 2>&1)"; then
    log "$name: ok   check_home"
  else
    log "$name: FAIL check_home"
    printf '%s\n' "$out" | grep -E 'FAIL|Error' | sed 's/^/        /'
    failed=1
  fi

  if out="$(ask "$dir")" && [[ "$out" == *pong* ]]; then
    log "$name: ok   hermes -z"
  else
    log "$name: FAIL hermes -z: $(printf '%s' "$out" | tail -1)"
    failed=1
  fi

  start="$(log_lines "$agent_log")"
  if out="$(ask "$dir" -m "$BOGUS")" && [[ "$out" == *pong* ]] && fallback_logged "$agent_log" "$start"; then
    log "$name: ok   forced fallback"
  else
    log "$name: FAIL forced fallback (answer: $(printf '%s' "$out" | tail -1))"
    failed=1
  fi
  return "$failed"
}

main() {
  local homes=("$@") bad=0
  if ((${#homes[@]} == 0)); then
    mapfile -t homes < <(discover_homes)
  fi
  if ((${#homes[@]} == 0)); then
    log "no Hermes homes found under $HERMES_ROOT"
    return 1
  fi
  for name in "${homes[@]}"; do
    smoke_home "$name" || bad=$((bad + 1))
  done
  log "done: $((${#homes[@]} - bad))/${#homes[@]} homes passed"
  return "$bad"
}

main "$@"
