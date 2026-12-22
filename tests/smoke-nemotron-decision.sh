#!/usr/bin/env bash
# Hermetic smoke test for recipes/deploy-nemotron-decision.sh — no docker, no
# network, no GPU.
# Layers:
#   1. bash -n syntax check
#   2. dry-run assertions (BF16 verified-cell default, NVFP4 opt-in, sidecar
#      memfrac + prefill knobs, lora join, env passthrough, metrics toggle)
#   3. refusal guards (unknown flag, bad checkpoint)
# Exit code is non-zero if any check fails.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RECIPE="recipes/deploy-nemotron-decision.sh"

FAILURES=0
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAILURES=$((FAILURES+1)); }

# --- 1. syntax ----------------------------------------------------------------
if bash -n "$ROOT/$RECIPE"; then pass "bash -n recipes/deploy-nemotron-decision.sh"; else fail "bash -n recipes/deploy-nemotron-decision.sh"; fi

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

check_dry_run "default dry-run (BF16 verified cell, auto sizing)" \
  "--name nemotron-decision" "lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d" \
  "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16" "--served-model-name nemotron-decision" \
  "--tp 1" "--host 0.0.0.0" "--port 30000" "--enable-metrics" \
  "python3 -m sglang.launch_server" "--oom-score-adj -900" "--enable-cache-report" \
  -- "$ROOT/$RECIPE" up --dry-run

check_absent "default passes no --mem-fraction-static (keeps the 128K prefill ceiling)" \
  "--mem-fraction-static" \
  -- "$ROOT/$RECIPE" up --dry-run

check_absent "default has no speculative decoding" "--speculative" \
  -- "$ROOT/$RECIPE" up --dry-run

check_absent "default has no multimodal flags (checkpoint rejects images)" \
  "--enable-multimodal" \
  -- "$ROOT/$RECIPE" up --dry-run

check_dry_run "--checkpoint nvfp4 (~6.6 GiB, Blackwell opt-in)" \
  "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4" \
  -- "$ROOT/$RECIPE" up --checkpoint nvfp4 --dry-run

check_dry_run "--lean = nvfp4 + 0.12 memfrac + 16K prefill sidecar profile" \
  "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4" "--mem-fraction-static 0.12" \
  "--max-prefill-tokens 16384" "lean profile" \
  -- "$ROOT/$RECIPE" up --lean --dry-run

check_dry_run "--lean respects an explicit --checkpoint override" \
  "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16" "--mem-fraction-static 0.12" \
  -- "$ROOT/$RECIPE" up --lean --checkpoint bf16 --dry-run

check_absent "--lean keeps an explicit --memfrac override" "--mem-fraction-static 0.12" \
  -- "$ROOT/$RECIPE" up --lean --memfrac 0.3 --dry-run

check_dry_run "--memfrac sidecar profile emits the flag + 16K-ceiling warning" \
  "--mem-fraction-static 0.35" "16K" \
  -- "$ROOT/$RECIPE" up --memfrac 0.35 --dry-run

check_dry_run "--max-prefill raises the ceiling explicitly" \
  "--max-prefill-tokens 32768" \
  -- "$ROOT/$RECIPE" up --max-prefill 32768 --dry-run

check_dry_run "--lora is repeatable: one flag, one value per adapter (SGLang nargs=*)" \
  "--lora-paths task=/opt/a triage=/opt/b" \
  -- "$ROOT/$RECIPE" up --lora task=/opt/a --lora triage=/opt/b --dry-run

check_dry_run "LORA_PATHS env (space-separated) splits into values" \
  "--lora-paths a=/x b=/y" \
  -- env LORA_PATHS="a=/x b=/y" "$ROOT/$RECIPE" up --dry-run

check_dry_run "--env passthrough reaches docker -e" "-e SGLANG_TEST_VAR=1" \
  -- "$ROOT/$RECIPE" up --env SGLANG_TEST_VAR=1 --dry-run

check_absent "--no-metrics drops --enable-metrics" "--enable-metrics" \
  -- "$ROOT/$RECIPE" up --no-metrics --dry-run

check_dry_run "name override is echoed" "--name mydecider" \
  -- env NAME=mydecider "$ROOT/$RECIPE" up --dry-run

check_dry_run "port override is echoed" "--port 30001" \
  -- "$ROOT/$RECIPE" up --port 30001 --dry-run

check_dry_run "MODEL env override is echoed" "--model-path my/fork-decision" \
  -- env MODEL=my/fork-decision "$ROOT/$RECIPE" up --dry-run

# --- 3. refusal guards ---------------------------------------------------------
refuse() {  # refuse <name> <needle> <cmd...>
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
  "$ROOT/$RECIPE" up --checkpoint fp8 --dry-run

refuse "unknown command refused" "unknown command" \
  "$ROOT/$RECIPE" frobnicate

echo
if [[ "$FAILURES" == "0" ]]; then
  echo "smoke-nemotron-decision: all checks passed"
  exit 0
fi
echo "smoke-nemotron-decision: $FAILURES check(s) FAILED"
exit 1