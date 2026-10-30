#!/usr/bin/env bash
# Smoke-test the hermes-litellm plugins in each Hermes home. Run it after every `hermes update`.
#
# Usage: smoke.sh [HOME...]
#   HOME is "root" (~/.hermes) or a profile name under ~/.hermes/profiles/.
#   Default: root ghhooks crew-worker crew-coordinator crew-verifier crew-content
#
# For each home:
#   1. scripts/check_home.py: provider loads, no custom:litellm, every litellm slot resolves with a key,
#      the live catalog gives a context size for every slot model.
#   2. `hermes -z` answers.
#   3. Forced fallback: `hermes -z -m <bogus model>` answers, and the agent log shows the fallback to litellm.
# Exit status: the number of failed homes (0 = all good). Each home costs two small model calls.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HERMES_ROOT="${HERMES_ROOT:-$HOME/.hermes}"
HERMES_BIN="${HERMES_BIN:-$HOME/.local/bin/hermes}"
RUNTIME_PY="${RUNTIME_PY:-$HOME/.local/bin/hermes-runtime-python}"
BOGUS="${SMOKE_BOGUS_MODEL:-hermes-bogus-model}"
CALL_TIMEOUT="${SMOKE_TIMEOUT:-240}"
DEFAULT_HOMES=(root ghhooks crew-worker crew-coordinator crew-verifier crew-content)

log() { printf '[smoke] %s\n' "$*"; }

home_dir() {
  case "$1" in
  root) printf '%s\n' "$HERMES_ROOT" ;;
  *) printf '%s/profiles/%s\n' "$HERMES_ROOT" "$1" ;;
  esac
}

log_lines() {
  if [[ -f "$1" ]]; then wc -l <"$1"; else echo 0; fi
}

ask() {
  HERMES_HOME="$1" timeout "$CALL_TIMEOUT" "$HERMES_BIN" -z "Reply with exactly: pong" "${@:2}" 2>&1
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
  if out="$(ask "$dir" -m "$BOGUS")" && [[ "$out" == *pong* ]] &&
    [[ "$(tail -n +"$((start + 1))" "$agent_log" | grep -F "Fallback activated: $BOGUS" | grep -cF "(litellm)")" -gt 0 ]]; then
    log "$name: ok   forced fallback to litellm"
  else
    log "$name: FAIL forced fallback (answer: $(printf '%s' "$out" | tail -1))"
    failed=1
  fi
  return "$failed"
}

main() {
  local homes=("$@") bad=0
  ((${#homes[@]})) || homes=("${DEFAULT_HOMES[@]}")
  for name in "${homes[@]}"; do
    smoke_home "$name" || bad=$((bad + 1))
  done
  log "done: $((${#homes[@]} - bad))/${#homes[@]} homes passed"
  return "$bad"
}

main "$@"
