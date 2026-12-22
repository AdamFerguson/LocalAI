#!/usr/bin/env bash
# Hermetic smoke test for recipes/deploy-muse-glimmer.sh — no docker, no network, no GPU.
# Layers:
#   1. bash -n syntax check
#   2. dry-run assertions (NVFP4+DFlash-2 default, BF16, --no-drafter, --text-only,
#      KV dtype overrides, ctx/pin overrides, env passthrough, name/memfrac overrides)
#   3. refusal guards (unknown flag, bad checkpoint, gguf/int4 out-of-scope, bad kv-dtype)
# Exit code is non-zero if any check fails.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RECIPE="recipes/deploy-muse-glimmer.sh"

FAILURES=0
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAILURES=$((FAILURES+1)); }

# --- 1. syntax ----------------------------------------------------------------
if bash -n "$ROOT/$RECIPE"; then pass "bash -n recipes/deploy-muse-glimmer.sh"; else fail "bash -n recipes/deploy-muse-glimmer.sh"; fi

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

check_dry_run "default dry-run (NVFP4 + DFlash-2; verified Spark cell + stability pins)" \
  "--name muse-glimmer" "--served-model-name muse-glimmer-1.5" \
  "lmsysorg/sglang:dev-muse-glimmer-15" \
  "--model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 " \
  "--speculative-draft-model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant" \
  "--speculative-algorithm DFLASH" \
  "--speculative-draft-model-quantization modelopt_fp4" \
  "--speculative-draft-kv-cache-dtype bf16" \
  "--speculative-num-draft-tokens 16" \
  "--kv-cache-dtype bf16" \
  "--reasoning-parser muse" "--tool-call-parser muse" \
  "--tp 1" \
  "--context-length 262144" "--max-running-requests 16" \
  "--max-total-tokens 1048576" "--oom-score-adj -900" \
  "--mem-fraction-static 0.80" "--enable-cache-report" \
  -- "$ROOT/$RECIPE" up --dry-run

check_absent "default keeps the vision tower on (no --language-model-only)" \
  "--language-model-only" \
  -- "$ROOT/$RECIPE" up --dry-run

check_dry_run "--checkpoint bf16 (BF16 target + BF16 assistant, no modelopt_fp4)" \
  "--model-path meta-models/Muse-Glimmer-1.5-30B " \
  "--speculative-draft-model-path meta-models/Muse-Glimmer-1.5-30B-assistant" \
  -- "$ROOT/$RECIPE" up --checkpoint bf16 --dry-run

check_absent "bf16 drops NVFP4 + modelopt_fp4" \
  "NVFP4" \
  "$ROOT/$RECIPE" up --checkpoint bf16 --dry-run

check_absent "--no-drafter drops the whole DFLASH block" \
  "DFLASH" \
  "$ROOT/$RECIPE" up --no-drafter --dry-run

check_absent "--no-drafter drops the assistant too" \
  "assistant" \
  "$ROOT/$RECIPE" up --no-drafter --dry-run

check_dry_run "DRAFTER=0 env also disables the drafter" \
  -- env DRAFTER=0 "$ROOT/$RECIPE" up --dry-run

check_dry_run "--text-only adds --language-model-only" \
  "--language-model-only" \
  -- "$ROOT/$RECIPE" up --text-only --dry-run

check_dry_run "--kv-dtype nvfp4 passes through with the loud SM121 warning" \
  "--kv-cache-dtype nvfp4" "SM121" \
  -- "$ROOT/$RECIPE" up --kv-dtype nvfp4 --dry-run

check_dry_run "--kv-dtype auto override" \
  "--kv-cache-dtype auto" \
  -- "$ROOT/$RECIPE" up --kv-dtype auto --dry-run

check_dry_run "--ctx 65536 (cookbook graph-capture headroom)" \
  "--context-length 65536" \
  -- "$ROOT/$RECIPE" up --ctx 65536 --dry-run

check_absent "--max-total-tokens '' drops the pin" \
  "--max-total-tokens" \
  -- "$ROOT/$RECIPE" up --max-total-tokens "" --dry-run

check_dry_run "--env passthrough reaches docker -e" \
  "-e SGLANG_TEST_VAR=1" \
  -- "$ROOT/$RECIPE" up --env SGLANG_TEST_VAR=1 --dry-run

check_dry_run "--oom-score-adj override" \
  "--oom-score-adj -500" \
  -- "$ROOT/$RECIPE" up --oom-score-adj -500 --dry-run

check_dry_run "--port override" \
  "--port 31000" \
  -- "$ROOT/$RECIPE" up --port 31000 --dry-run

check_dry_run "name override is echoed" \
  "--name mymuse" \
  -- env NAME=mymuse "$ROOT/$RECIPE" up --dry-run

check_dry_run "memfrac env override + dedicated-node NOTE" \
  "--mem-fraction-static 0.55" "FREE AT STARTUP" \
  -- env MEMFRAC=0.55 "$ROOT/$RECIPE" up --dry-run

# --- 3. refusal guards ---------------------------------------------------------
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

refuse "unknown flag refused" "unknown flag" \
  "$ROOT/$RECIPE" up --not-a-real-flag --dry-run

refuse "bad checkpoint refused" "--checkpoint must be" \
  "$ROOT/$RECIPE" up --checkpoint fp9 --dry-run

refuse "gguf checkpoint refused (out of scope)" "out of scope" \
  "$ROOT/$RECIPE" up --checkpoint gguf --dry-run

refuse "packed int4 checkpoint refused (engine-author format)" "engine-author" \
  "$ROOT/$RECIPE" up --checkpoint int4 --dry-run

refuse "bad kv-dtype refused" "--kv-dtype must be" \
  "$ROOT/$RECIPE" up --kv-dtype fp8_e4m3 --dry-run

refuse "bad DRAFTER refused" "DRAFTER must be" \
  env DRAFTER=2 "$ROOT/$RECIPE" up --dry-run

echo
if [[ "$FAILURES" == "0" ]]; then
  echo "smoke-muse-glimmer: all checks passed"
  exit 0
fi
echo "smoke-muse-glimmer: $FAILURES check(s) FAILED"
exit 1
