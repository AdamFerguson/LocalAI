#!/usr/bin/env bash
# Hermetic smoke test for recipes/deploy-nemochonk-engine.sh — no git, no
# nvcc, no GPU, no network, no clone. The recipe's --dry-run prints its plan
# and touches nothing, which is what these assertions pin.
# Layers:
#   1. bash -n syntax check
#   2. dry-run assertions (pinned repo+ref, build/test/launch steps, env plan)
#   3. override behavior (--slots, --ctx, --quant, --port, --mtp-steps,
#      --no-tests, --no-build, --env passthrough, --repo-dir, --wait)
#   4. refusal guards (unknown flag, --slots > 32, bad --quant, unknown cmd)
#   5. Makefile wiring (RECIPES + test target)
# Exit code is non-zero if any check fails.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RECIPE="recipes/deploy-nemochonk-engine.sh"

FAILURES=0
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAILURES=$((FAILURES+1)); }

# --- 1. syntax ----------------------------------------------------------------
if bash -n "$ROOT/$RECIPE"; then pass "bash -n recipes/deploy-nemochonk-engine.sh"; else fail "bash -n recipes/deploy-nemochonk-engine.sh"; fi

# --- helpers ------------------------------------------------------------------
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
      fail "$name: output missing '$needle' (got: ${output:0:400})"; return
    fi
  done
  pass "$name"
}

check_absent() {
  local name="$1" absent="$2"; shift 2
  if [[ "$1" == "--" ]]; then shift; fi
  local output
  if ! output="$("$@" 2>&1)"; then
    fail "$name: command exited non-zero ($output)"; return
  fi
  if [[ "$output" == *"$absent"* ]]; then
    fail "$name: output should not contain '$absent' (got: ${output:0:400})"; return
  fi
  pass "$name"
}

expect_fail() {
  local name="$1" needle="$2"; shift 2
  local output
  if output="$("$@" 2>&1)"; then
    fail "$name: command should have exited non-zero"; return
  fi
  if [[ "$output" == *"$needle"* ]]; then pass "$name"; else
    fail "$name: error message missing '$needle' (got: ${output:0:400})"; return
  fi
}

# --- 2. default dry-run -------------------------------------------------------
check_dry_run "default dry-run (v1.04 pin, native build, verified-cell env)" \
  "github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark.git" \
  "v1.04" "nemochonk-engine" \
  "TARGET=spark" "33 kernel suites" \
  "./start.sh" \
  "PORT=8888" "MAX_SEQ_LEN=524288" "MAX_SLOTS=8" \
  "GDP_QUANT=mxfp8" "TRUNK_QUANT=mxfp8" "LM_HEAD_QUANT=mxfp8" \
  "MTP_STEPS=3" "HTTP_WORKERS=4" "ENGINE_TIMEOUT=1800" "SMOKE_TEST=1" \
  "mistral-common[opencv]" \
  "nvcc" "R580" "compute_cap" \
  -- "$ROOT/$RECIPE" up --dry-run

check_dry_run "--slots 16 (concurrency knob)" "MAX_SLOTS=16" \
  -- "$ROOT/$RECIPE" up --slots 16 --dry-run

check_dry_run "--ctx 1048576 (1M opt-in, warns)" "MAX_SEQ_LEN=1048576" "kernel-verified" \
  -- "$ROOT/$RECIPE" up --ctx 1048576 --dry-run

check_dry_run "--quant mxfp4 (dual-weight decode; lm_head forced mxfp8)" \
  "GDP_QUANT=mxfp4" "TRUNK_QUANT=mxfp4" "LM_HEAD_QUANT=mxfp8" \
  -- "$ROOT/$RECIPE" up --quant mxfp4 --dry-run

check_dry_run "--quant bf16" "GDP_QUANT=bf16" "TRUNK_QUANT=bf16" \
  -- "$ROOT/$RECIPE" up --quant bf16 --dry-run

check_dry_run "--port/--host/--model-name overrides" "PORT=9999" "HOST=127.0.0.1" "MODEL_NAME=custom-name" \
  -- "$ROOT/$RECIPE" up --port 9999 --host 127.0.0.1 --model-name custom-name --dry-run

check_absent "loopback host suppresses the keyless warning" "keyless" \
  -- "$ROOT/$RECIPE" up --host 127.0.0.1 --dry-run

check_dry_run "--mtp-steps 0 (MTP + PCA sidecar off)" "MTP_STEPS=0" \
  -- "$ROOT/$RECIPE" up --mtp-steps 0 --dry-run

check_absent "--no-tests drops the test gate" "33 kernel suites" \
  -- "$ROOT/$RECIPE" up --no-tests --dry-run

check_absent "--no-build drops the build step" "TARGET=spark" \
  -- "$ROOT/$RECIPE" up --no-build --dry-run

check_dry_run "--env passthrough reaches the plan" "NC_KV_POOL_PAGES=32768" \
  -- "$ROOT/$RECIPE" up --env NC_KV_POOL_PAGES=32768 --dry-run

check_dry_run "--repo-dir + --wait overrides" "/opt/nc-engine" "ENGINE_TIMEOUT=2400" \
  -- "$ROOT/$RECIPE" up --repo-dir /opt/nc-engine --wait 2400 --dry-run

# --- 3. refusal guards ---------------------------------------------------------
expect_fail "unknown flag refused" "unknown flag" \
  "$ROOT/$RECIPE" up --bogus-flag --dry-run

expect_fail "--slots 33 refused (R<=32 continuous batching)" "R=32" \
  "$ROOT/$RECIPE" up --slots 33 --dry-run

expect_fail "--slots 0 refused" "1..32" \
  "$ROOT/$RECIPE" up --slots 0 --dry-run

expect_fail "bad --quant refused" "bf16 | mxfp8" \
  "$ROOT/$RECIPE" up --quant int4 --dry-run

expect_fail "bad --lm-head-quant refused (no mxfp4 lm_head)" "bf16 | mxfp8" \
  "$ROOT/$RECIPE" up --lm-head-quant mxfp4 --dry-run

expect_fail "bad --mtp-steps refused" "0..8" \
  "$ROOT/$RECIPE" up --mtp-steps 99 --dry-run

expect_fail "unknown command refused" "unknown command" \
  "$ROOT/$RECIPE" bogus-cmd

# --- 4. Makefile wiring --------------------------------------------------------
if grep -qE '^RECIPES .*nemochonk-engine' "$ROOT/Makefile"; then
  pass "Makefile RECIPES includes nemochonk-engine"
else
  fail "Makefile RECIPES missing nemochonk-engine"
fi
if grep -q 'smoke-nemochonk-engine' "$ROOT/Makefile"; then
  pass "Makefile test target runs smoke-nemochonk-engine"
else
  fail "Makefile test target missing smoke-nemochonk-engine"
fi

echo
if (( FAILURES )); then
  echo "smoke-nemochonk-engine: $FAILURES check(s) FAILED"
  exit 1
fi
echo "smoke-nemochonk-engine: all checks passed"
