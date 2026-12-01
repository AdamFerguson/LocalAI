#!/usr/bin/env bash
# Hermetic smoke test for recipes/deploy-lingsante.sh — no docker, no network,
# no GPU. No real container is ever started. Layers:
#   1. bash -n syntax check
#   2. dry-run assertions (default hole, SERVE_CMD set, name override)
#   3. refusal guards (mxfp4-tp4, unknown flag, missing pack)
# Exit code is non-zero if any check fails.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RECIPE="recipes/deploy-lingsante.sh"

FAILURES=0
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAILURES=$((FAILURES+1)); }

# --- 1. syntax ----------------------------------------------------------------
if bash -n "$ROOT/$RECIPE"; then pass "bash -n recipes/deploy-lingsante.sh"; else fail "bash -n recipes/deploy-lingsante.sh"; fi

# --- 2. dry-run assertions ----------------------------------------------------
check_dry_run() {
  local name="$1"; shift
  local needles=()
  while [[ "$1" != "--" ]]; do needles+=("$1"); shift; done
  shift
  local output
  if ! output="$("$@" 2>&1)"; then
    fail "$name: command exited non-zero ($output)"; return
  fi
  local needle
  for needle in "${needles[@]}"; do
    if [[ "$output" != *"$needle"* ]]; then
      fail "$name: output missing '$needle' (got: $output)"; return
    fi
  done
  pass "$name"
}

check_dry_run "default dry-run (name, image, pack mount, serve hole)" \
  "--name lingsante" "ghcr.io/theroyallab/tabbyapi:latest" "/model:ro" "<SERVE_CMD not set>" \
  -- "$ROOT/$RECIPE" up --dry-run

check_dry_run "SERVE_CMD is echoed into the dry-run docker command" \
  "python3 /model/server.py --config /model/config.yml" \
  -- env SERVE_CMD="python3 /model/server.py --config /model/config.yml" "$ROOT/$RECIPE" up --dry-run

check_dry_run "name override is echoed" \
  "--name mylingsante" \
  -- env NAME=mylingsante "$ROOT/$RECIPE" up --dry-run

# --- 3. refusal guards ----------------------------------------------------------
refuse() {  # refuse <name> <needle-regex> <cmd...>
  local name="$1" needle="$2"; shift 2
  local out rc
  out="$("$@" 2>&1)"; rc=$?
  if [[ "$rc" != "0" && "$out" == *"$needle"* ]]; then
    pass "$name"
  else
    fail "$name (rc=$rc, out=$out)"
  fi
}

refuse "mxfp4-tp4 (vendor path refused on 2 nodes)" "not serviceable" \
  "$ROOT/$RECIPE" up --profile mxfp4-tp4 --dry-run

refuse "unknown flag refused" "unknown flag" \
  "$ROOT/$RECIPE" up --not-a-real-flag --dry-run

# missing pack must refuse with the download instructions, before docker is tried
TMP_MISSING="$(mktemp -d "${TMPDIR:-/tmp}/lingsante-smoke-nopack.XXXXXX")"
refuse "missing pack refused with download instructions" "pack not found" \
  env SERVE_CMD="true" PACK="$TMP_MISSING" "$ROOT/$RECIPE" up --wait 0
rm -rf "$TMP_MISSING"

echo
if [[ "$FAILURES" == "0" ]]; then
  echo "smoke-lingsante: all checks passed"
  exit 0
fi
echo "smoke-lingsante: $FAILURES check(s) FAILED"
exit 1
