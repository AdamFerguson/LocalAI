#!/usr/bin/env bash
# Hermetic smoke test for recipes/deploy-nemochonk-nano.sh — no docker, no
# network, no GPU.
# Layers:
#   1. bash -n syntax check
#   2. dry-run assertions (pinned image, model, served name, mistral
#      tokenizer/parsers, MTP spec-config, GMU/ctx/seqs/batched-tokens
#      defaults, port, metrics toggle, privileged+host-network run args)
#   3. override behavior (--ctx, --no-spec, --memfrac, --max-seqs)
#   4. refusal guard (unknown flag)
#   5. Makefile wiring (RECIPES + test target)
# Exit code is non-zero if any check fails.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RECIPE="recipes/deploy-nemochonk-nano.sh"

FAILURES=0
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAILURES=$((FAILURES+1)); }

# --- 1. syntax ----------------------------------------------------------------
if bash -n "$ROOT/$RECIPE"; then pass "bash -n recipes/deploy-nemochonk-nano.sh"; else fail "bash -n recipes/deploy-nemochonk-nano.sh"; fi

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

check_dry_run "default dry-run (stock checkpoint, pinned nightly, verified-cell defaults)" \
  "--name nemochonk-nano" "vllm/vllm-openai:nightly-fc6955592016cc3ab267446c9613936ef35e7823" \
  "mistralai/NemoChonk-Nano-95B-A7B-Preview" "--served-model-name nemochonk-nano" \
  "--tokenizer-mode mistral" "--reasoning-parser mistral" "--tool-call-parser mistral" \
  "--enable-auto-tool-choice" "--tensor-parallel-size 1" "--host 0.0.0.0" "--port 30000" \
  "--gpu-memory-utilization 0.75" "--max-model-len 262144" "--max-num-seqs 256" \
  "--max-num-batched-tokens 8192" "--speculative-config" "mtp" "num_speculative_tokens" \
  "--enable-metrics" "--oom-score-adj -900" "--privileged" "--network host" \
  -- "$ROOT/$RECIPE" up --dry-run

check_dry_run "--ctx 1048576 opt-in (warns)" "--max-model-len 1048576" "UNPROVEN" \
  -- "$ROOT/$RECIPE" up --ctx 1048576 --dry-run

check_absent "--no-spec drops the MTP speculative-config" "--speculative-config" \
  -- "$ROOT/$RECIPE" up --no-spec --dry-run

check_dry_run "--memfrac override (gpu-memory-utilization)" "--gpu-memory-utilization 0.85" \
  -- "$ROOT/$RECIPE" up --memfrac 0.85 --dry-run

check_dry_run "--max-seqs + --batched-tokens overrides" "--max-num-seqs 32" "--max-num-batched-tokens 4096" \
  -- "$ROOT/$RECIPE" up --max-seqs 32 --batched-tokens 4096 --dry-run

check_absent "--no-metrics drops the metrics flag" "--enable-metrics" \
  -- "$ROOT/$RECIPE" up --no-metrics --dry-run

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

expect_fail "unknown flag refused" "unknown flag" \
  "$ROOT/$RECIPE" up --bogus-flag --dry-run

# --- 4. Makefile wiring --------------------------------------------------------
if grep -qE '^RECIPES .*nemochonk-nano' "$ROOT/Makefile"; then
  pass "Makefile RECIPES includes nemochonk-nano"
else
  fail "Makefile RECIPES missing nemochonk-nano"
fi
if grep -q 'smoke-nemochonk-nano' "$ROOT/Makefile"; then
  pass "Makefile test target runs smoke-nemochonk-nano"
else
  fail "Makefile test target missing smoke-nemochonk-nano"
fi

echo
if (( FAILURES )); then
  echo "smoke-nemochonk-nano: $FAILURES check(s) FAILED"
  exit 1
fi
echo "smoke-nemochonk-nano: all checks passed"
