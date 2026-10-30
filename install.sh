#!/usr/bin/env bash
# Install the hermes-litellm plugins into one or more Hermes homes. Idempotent.
#
# Usage: install.sh [--dry-run] HOME...
#   HOME is "root" (~/.hermes) or a profile name under ~/.hermes/profiles/.
#
# What each home gets (links point into this checkout):
#   all homes          litellm/             -> plugins/model-providers/litellm
#   root + crew-*      nous-quota-fallback/ -> plugins/nous-quota-fallback, plus `plugins enable`
#   root               litellm-quota/       -> plugins/litellm-quota (the old dir moves to ~/.hermes/backups/)
#
# Before any config.yaml change, the file is copied to config.yaml.bak-litellm-provider-YYYYMMDD
# (once per day; an existing backup is never overwritten). Each home is checked after install:
# the litellm profile must load, and nous-quota-fallback must be listed as enabled.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HERMES_ROOT="${HERMES_ROOT:-$HOME/.hermes}"
HERMES_BIN="${HERMES_BIN:-$HOME/.local/bin/hermes}"
RUNTIME_PY="${RUNTIME_PY:-$HOME/.local/bin/hermes-runtime-python}"
STAMP="$(date +%Y%m%d)"
DRY_RUN=0

log() { printf '[install] %s\n' "$*"; }
die() {
  printf '[install] ERROR: %s\n' "$*" >&2
  exit 1
}
run() {
  if ((DRY_RUN)); then log "dry-run: $*"; else "$@"; fi
}

home_dir() {
  case "$1" in
  root) printf '%s\n' "$HERMES_ROOT" ;;
  *) printf '%s/profiles/%s\n' "$HERMES_ROOT" "$1" ;;
  esac
}

backup_config() {
  local cfg="$1/config.yaml" bak="$1/config.yaml.bak-litellm-provider-$STAMP"
  [[ -f "$cfg" ]] || die "no config.yaml in $1"
  if [[ -e "$bak" ]]; then
    log "backup exists: $bak"
  else
    run cp -p "$cfg" "$bak"
    log "backup: $bak"
  fi
}

# link SRC DEST: create or refresh a symlink; refuse to replace a real file or directory.
link() {
  local src="$1" dest="$2"
  if [[ -L "$dest" ]]; then
    [[ "$(readlink "$dest")" == "$src" ]] && {
      log "ok: $dest"
      return
    }
  elif [[ -e "$dest" ]]; then
    die "$dest exists and is not a symlink; move it away first"
  fi
  run mkdir -p "$(dirname "$dest")"
  run ln -sfn "$src" "$dest"
  log "linked: $dest -> $src"
}

# The deployed litellm-quota is a real directory: park it outside plugins/ (a copy inside would load twice).
replace_litellm_quota() {
  local dest="$1/plugins/litellm-quota" park="$HERMES_ROOT/backups/litellm-quota-$STAMP"
  if [[ -d "$dest" && ! -L "$dest" ]]; then
    [[ -e "$park" ]] && die "$park already exists"
    run mkdir -p "$HERMES_ROOT/backups"
    run mv "$dest" "$park"
    log "parked old litellm-quota: $park"
    if ((DRY_RUN)); then # the mv above did not run, so link() would still see the real directory
      log "dry-run: ln -sfn $REPO/litellm-quota $dest"
      return
    fi
  fi
  link "$REPO/litellm-quota" "$dest"
}

is_enabled() {
  HERMES_HOME="$1" "$RUNTIME_PY" -c '
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1])) or {}
sys.exit(0 if sys.argv[2] in ((cfg.get("plugins") or {}).get("enabled") or []) else 1)
' "$1/config.yaml" "$2"
}

enable_plugin() {
  if is_enabled "$1" "$2"; then
    log "already enabled: $2"
    return
  fi
  backup_config "$1"
  run env HERMES_HOME="$1" "$HERMES_BIN" plugins enable "$2"
}

verify_provider() {
  local out
  out="$(HERMES_HOME="$1" "$RUNTIME_PY" -c '
from providers import get_provider_profile
p = get_provider_profile("litellm")
print(type(p).__name__ if p else "MISSING", type(p).__module__ if p else "")
')"
  [[ "$out" == LiteLLMProfile* ]] || die "$1: litellm profile did not load ($out)"
  log "verified provider: $out"
}

verify_enabled() {
  is_enabled "$1" "$2" || die "$1: $2 not in plugins.enabled"
  log "verified enabled: $2"
}

install_home() {
  local name="$1" dir
  dir="$(home_dir "$name")"
  [[ -d "$dir" ]] || die "no such home: $dir"
  log "== $name ($dir)"
  link "$REPO/litellm" "$dir/plugins/model-providers/litellm"
  if [[ "$name" == root || "$name" == crew-* ]]; then
    link "$REPO/nous-quota-fallback" "$dir/plugins/nous-quota-fallback"
    enable_plugin "$dir" nous-quota-fallback
  fi
  if [[ "$name" == root ]]; then replace_litellm_quota "$dir"; fi
  if ((! DRY_RUN)); then
    verify_provider "$dir"
    if [[ "$name" == root || "$name" == crew-* ]]; then verify_enabled "$dir" nous-quota-fallback; fi
  fi
}

main() {
  [[ "${1:-}" == --dry-run ]] && {
    DRY_RUN=1
    shift
  }
  (($#)) || die "usage: install.sh [--dry-run] HOME... (root or a profile name)"
  for name in "$@"; do install_home "$name"; done
  log "done"
}

main "$@"
