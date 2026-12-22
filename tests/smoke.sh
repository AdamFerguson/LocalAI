#!/usr/bin/env bash
# Hermetic smoke test for recipes/deploy-inkling.sh — no docker, no network,
# no GPU. Three layers:
#   1. bash -n syntax check
#   2. --dry-run assertions (tuned, agents, overlay DSpark, overlay+DFlash2)
#   3. fake-docker `up` runs (overlay, overlay+dflash) asserting the
#      container is invoked with the right entrypoint and env
# Exit code is non-zero if any check fails.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RECIPE="recipes/deploy-inkling.sh"
FIX="$ROOT/tests/fixtures"
SMOKE_TMP="$(mktemp -d "${TMPDIR:-/tmp}/inkling-smoke.XXXXXX")"
trap 'rm -rf "$SMOKE_TMP"' EXIT

FAILURES=0
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAILURES=$((FAILURES+1)); }

# --- 1. syntax ----------------------------------------------------------------
if bash -n "$RECIPE"; then pass "bash -n recipes/deploy-inkling.sh"; else fail "bash -n recipes/deploy-inkling.sh"; fi

# --- 2. dry-run assertions ----------------------------------------------------
# check_dry_run <name> <needles...> -- <command...>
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
      fail "$name: output missing '$needle'"; return
    fi
  done
  pass "$name"
}

check_dry_run "tuned default (page 16, DSpark, no overlay)" \
  "--page-size 16" "--speculative-algorithm DSPARK" "lmsysorg/sglang:inkling-2-mini" \
  "--enable-cache-report" \
  -- "$ROOT/$RECIPE" up --dry-run

check_dry_run "agents profile (360K, 0.85, graph bs 16, cap 8)" \
  "--context-length 360000" "--mem-fraction-static 0.85" "--cuda-graph-max-bs-decode 16" "--max-running-requests 8" \
  -- "$ROOT/$RECIPE" up --profile agents --dry-run

check_dry_run "overlay DSpark (page 128, packed KV, r2-theta004)" \
  "--page-size 128" "INKLING_KV12S=1" "INKLING_KV12S=1" "INKLING_VERIFY_CAP=policy:/opt/inkling-overlay/inkling_vcap/policies/r2-theta004.json" "--swa-full-tokens-ratio 0.037" \
  -- "$ROOT/$RECIPE" up --overlay --dry-run

check_dry_run "overlay DFlash2 (dfpolicy cap, draft mount, ring, block verification)" \
  "INKLING_VERIFY_CAP=dfpolicy:/opt/inkling-overlay/inkling_vcap/policies/df-SLDF2x.json" \
  "--speculative-algorithm DFLASH" "--speculative-draft-model-path /draft" "--speculative-use-block-verification" \
  "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1" "--page-size 128" \
  -- "$ROOT/$RECIPE" up --overlay --dflash --dry-run

# the --profile guard must refuse the combination with a clear message
out="$("$ROOT/$RECIPE" up --profile agents --overlay --dflash --dry-run 2>&1)" && rc=0 || rc=$?
if [[ "$rc" != "0" && "$out" == *"--profile is for the tuned profile"* ]]; then
  pass "overlay + profile guard (refused with a clear message)"
else
  fail "overlay + profile guard (expected refusal): rc=$rc out=$out"
fi

# --- 3. fake-docker up runs ----------------------------------------------------
export CACHE="$SMOKE_TMP/cache"
export OVERLAY_DIR="$FIX/overlay"
export OVERLAY_COMMIT="$(cat "$FIX/overlay/.commit")"
export DFLASH2_DIR="$FIX/dflash2"
export PATH="$FIX/../fakebin:$PATH"
export SMOKE_LOG="$SMOKE_TMP/runlog"
export DFLASH2_SHA256
# the pinned/checked format is "hash SP FILE" (one space) — the recipe's
# in-container check then does sed 's/ /  /' to turn it into sha256sum -c's
# "hash  FILE" (two spaces) form. Compute one-space lines from sha256sum's output.
DFLASH2_SHA256="$(cd "$DFLASH2_DIR" && sha256sum sglang_inkling_dflash2.py config.json model.safetensors | sed 's/  / /g')"

# overlay + DSpark: container is invoked, packed store + static ragged verify mode
if "$ROOT/$RECIPE" up --overlay --wait 0 >/dev/null 2>&1; then
  if grep -q "INKLING_KV12S=1" "$SMOKE_LOG" && grep -q "SGLANG_RAGGED_VERIFY_MODE=static" "$SMOKE_LOG"; then
    pass "fake-docker overlay DSpark (packed store, static verify)"
  else
    fail "fake-docker overlay DSpark (missing packed-store/static-verify args)"
  fi
else
  fail "fake-docker overlay DSpark (up failed — run without --wait 0 and inspect)"
fi

# overlay + DFlash2: in-container entrypoint, dfpolicy cap, draft mount
if "$ROOT/$RECIPE" up --overlay --dflash --wait 0 >/dev/null 2>&1; then
  if grep -q -- "--entrypoint bash" "$SMOKE_LOG" && grep -q "dfpolicy:/opt/inkling-overlay/inkling_vcap/policies/df-SLDF2x.json" "$SMOKE_LOG" \
     && grep -q "INKLING_KV12S_DFLASH_SETTLE=shared" "$SMOKE_LOG" \
     && grep -q "$DFLASH2_DIR:/draft:ro" "$SMOKE_LOG"; then
    pass "fake-docker overlay DFlash2 (entrypoint, dfpolicy cap, /draft mount)"
  else
    fail "fake-docker overlay DFlash2 (missing dfpolicy cap / /draft mount / settle)"
  fi
else
  fail "fake-docker overlay DFlash2 (up failed)"
fi

echo
if [[ "$FAILURES" == "0" ]]; then
  echo "smoke: all checks passed"
  exit 0
fi
echo "smoke: $FAILURES check(s) FAILED"
exit 1
