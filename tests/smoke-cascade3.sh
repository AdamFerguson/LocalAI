#!/usr/bin/env bash
# Hermetic smoke test for recipes/deploy-cascade3.sh — no docker, no network,
# no GPU.
# Layers:
#   1. bash -n syntax check
#   2. dry-run assertions (BF16 default, image pin, served name, pool/ctx/
#      memfrac/kv/ssm/parser defaults, metrics toggle, override flags)
#   3. refusal guards (quantized checkpoints, unknown flag)
#   4. Makefile wiring (RECIPES + test target)
# Exit code is non-zero if any check fails.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RECIPE="recipes/deploy-cascade3.sh"

FAILURES=0
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAILURES=$((FAILURES+1)); }

# --- 1. syntax ----------------------------------------------------------------
if bash -n "$ROOT/$RECIPE"; then pass "bash -n recipes/deploy-cascade3.sh"; else fail "bash -n recipes/deploy-cascade3.sh"; fi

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

check_absent() {
  local name="$1" absent="$2"; shift 2
  if [[ "$1" == "--" ]]; then shift; fi
  local output
  if ! output="$("$@" 2>&1)"; then
    fail "$name: command exited non-zero ($output)"; return
  fi
  if [[ "$output" == *"$absent"* ]]; then
    fail "$name: output should not contain '$absent' (got: $output)"; return
  fi
  pass "$name"
}

check_dry_run "default dry-run (BF16, pinned nightly, multi-agent defaults)" \
  "--name cascade3" "lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d" \
  "nvidia/Nemotron-Labs-Cascade-3-30B-A3B" "--served-model-name nemotron-cascade-3" \
  "--tp 1" "--host 0.0.0.0" "--port 30000" \
  "--context-length 524288" "--max-total-tokens 1048576" "--max-running-requests 16" \
  "--mem-fraction-static 0.75" "--kv-cache-dtype auto" "--mamba-ssm-dtype bfloat16" \
  "--tool-call-parser qwen3_coder" "--reasoning-parser nemotron_3" \
  "--enable-metrics" "--oom-score-adj -900" "--enable-cache-report" "python3 -m sglang.launch_server" \
  -- "$ROOT/$RECIPE" up --dry-run

check_dry_run "--memfrac override" "--mem-fraction-static 0.5" \
  -- "$ROOT/$RECIPE" up --memfrac 0.5 --dry-run

check_dry_run "--ctx override (1M opt-in)" "--context-length 1048576" \
  -- "$ROOT/$RECIPE" up --ctx 1048576 --dry-run

check_dry_run "--ssm-dtype float32 (card recommendation)" "--mamba-ssm-dtype float32" \
  -- "$ROOT/$RECIPE" up --ssm-dtype float32 --dry-run

check_dry_run "--tool-parser override" "--tool-call-parser hermes" \
  -- "$ROOT/$RECIPE" up --tool-parser hermes --dry-run

check_absent "--max-total-tokens '' unpins the pool" "--max-total-tokens" \
  -- "$ROOT/$RECIPE" up --max-total-tokens "" --dry-run

check_absent "--no-metrics drops the metrics flag" "--enable-metrics" \
  -- "$ROOT/$RECIPE" up --no-metrics --dry-run

check_absent "--reasoning-parser '' drops the parser flag" "--reasoning-parser" \
  -- "$ROOT/$RECIPE" up --reasoning-parser "" --dry-run

# --- 3. refusal guards ---------------------------------------------------------
expect_fail() {
  local name="$1" needle="$2"; shift 2
  local output
  if output="$("$@" 2>&1)"; then
    fail "$name: command should have exited non-zero"; return
  fi
  if [[ "$output" == *"$needle"* ]]; then pass "$name"; else
    fail "$name: error message missing '$needle' (got: $output)"; return
  fi
}

expect_fail "--checkpoint nvfp4 refused (no vendor quant yet)" "no vendor quantized checkpoint" \
  "$ROOT/$RECIPE" up --checkpoint nvfp4 --dry-run
expect_fail "--checkpoint gguf refused" "no vendor quantized checkpoint" \
  "$ROOT/$RECIPE" up --checkpoint gguf --dry-run
expect_fail "unknown flag refused" "unknown flag" \
  "$ROOT/$RECIPE" up --bogus-flag --dry-run

# --- 4. Makefile wiring --------------------------------------------------------
if grep -qE '^RECIPES .*cascade3' "$ROOT/Makefile"; then
  pass "Makefile RECIPES includes cascade3"
else
  fail "Makefile RECIPES missing cascade3"
fi
if grep -q 'smoke-cascade3' "$ROOT/Makefile"; then
  pass "Makefile test target runs smoke-cascade3"
else
  fail "Makefile test target missing smoke-cascade3"
fi

echo
if (( FAILURES )); then
  echo "smoke-cascade3: $FAILURES check(s) FAILED"
  exit 1
fi
echo "smoke-cascade3: all checks passed"
