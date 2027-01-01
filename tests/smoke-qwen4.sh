#!/usr/bin/env bash
# Hermetic smoke test for recipes/deploy-qwen4.sh — no docker, no network, no GPU.
# Layers:
#   1. bash -n syntax check
#   2. dry-run assertions (BF16 default, FP8, NVFP4, --speculative none, --text-only, name override)
#   3. refusal guards (unknown flag, bad checkpoint, bad speculative)
# Exit code is non-zero if any check fails.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RECIPE="recipes/deploy-qwen4.sh"

FAILURES=0
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAILURES=$((FAILURES+1)); }

# --- 1. syntax ----------------------------------------------------------------
if bash -n "$ROOT/$RECIPE"; then pass "bash -n recipes/deploy-qwen4.sh"; else fail "bash -n recipes/deploy-qwen4.sh"; fi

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

check_dry_run "default dry-run (NVFP4+MTP; v1.0.1 image, 0.65 vendor cell, ctx 512K, pool 4M ceiling, KV auto->FP4)" \
  "--name qwen4" "lmsysorg/sglang:v1.0.1@sha256:a5e89fd8" "RadixArk/Qwen4-35B-A3B-NVFP4" \
  "--mem-fraction-static 0.65" "--no-ple-offload-embedding" \
  "--trust-remote-code" "--tp 1" \
  "--qsa-indexer-dtype fp8_e4m3" "--linear-attn-prefill-backend flashinfer" \
  "--linear-attn-decode-backend flashinfer" "--mamba-ssm-dtype bfloat16" \
  "--reasoning-parser qwen4" "--tool-call-parser qwen4" \
  "--speculative-algorithm NEXTN" "--speculative-num-steps 3" \
  "--speculative-eagle-topk 1" "--speculative-num-draft-tokens 4" \
  "--context-length 524288" "--max-running-requests 16" \
  "--max-total-tokens 4194304" "--oom-score-adj -900" "--kv-cache-dtype auto" \
  "--enable-multimodal" "--enable-cache-report" \
  -- "$ROOT/$RECIPE" up --dry-run

check_dry_run "--ctx 1048576 opts into the full window" "--context-length 1048576" \
  -- "$ROOT/$RECIPE" up --ctx 1048576 --dry-run

check_dry_run "--mtp-steps 2 -> NEXTN 2/1/3" "--speculative-num-steps 2" \
  "--speculative-num-draft-tokens 3" \
  -- "$ROOT/$RECIPE" up --mtp-steps 2 --dry-run

check_dry_run "--mtp-steps 1 -> NEXTN 1/1/2" "--speculative-num-steps 1" \
  "--speculative-num-draft-tokens 2" \
  -- "$ROOT/$RECIPE" up --mtp-steps 1 --dry-run

check_absent "--max-total-tokens '' drops the pin" "--max-total-tokens" \
  -- "$ROOT/$RECIPE" up --max-total-tokens "" --dry-run

check_dry_run "--env passthrough reaches docker -e" "-e SGLANG_TEST_VAR=1" \
  -- "$ROOT/$RECIPE" up --env SGLANG_TEST_VAR=1 --dry-run

check_dry_run "--oom-score-adj override" "--oom-score-adj -500" \
  -- "$ROOT/$RECIPE" up --oom-score-adj -500 --dry-run

check_dry_run "fp8 checkpoint (Qwen repo, PLE in unified memory, 0.60)" \
  "Qwen/Qwen4-35B-A3B-FP8" "--mem-fraction-static 0.60" \
  -- "$ROOT/$RECIPE" up --checkpoint fp8 --dry-run

check_dry_run "bf16 checkpoint (Qwen repo, PLE file offload, 0.70)" \
  "Qwen/Qwen4-35B-A3B " "--mem-fraction-static 0.70" "--ple-offload-backend file" \
  -- "$ROOT/$RECIPE" up --checkpoint bf16 --dry-run

check_absent "--speculative none drops NEXTN" "NEXTN" \
  "$ROOT/$RECIPE" up --speculative none --dry-run

check_dry_run "--text-only disables multimodal" "--disable-multimodal" \
  -- "$ROOT/$RECIPE" up --text-only --dry-run

check_absent "--text-only does not enable multimodal" "--enable-multimodal" \
  -- "$ROOT/$RECIPE" up --text-only --dry-run

check_dry_run "name override is echoed" "--name myqwen4" \
  -- env NAME=myqwen4 "$ROOT/$RECIPE" up --dry-run

check_dry_run "memfrac env override is echoed" "--mem-fraction-static 0.55" \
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

refuse "DFlash2 on any published lmsysorg image is refused" "Qwen4" \
  "$ROOT/$RECIPE" up --speculative dflash2 --dry-run

refuse "bf16 + DFlash2 (unsupported cell) is refused" "no bf16 + dflash2 cell" \
  "$ROOT/$RECIPE" up --checkpoint bf16 --speculative dflash2 --image custom/img --ack-dflash2-taps --dry-run

refuse "bad speculative refused" "--speculative must be" \
  "$ROOT/$RECIPE" up --speculative wat --dry-run

refuse "bad mtp-steps refused" "--mtp-steps must be" \
  "$ROOT/$RECIPE" up --mtp-steps 9 --dry-run

refuse "nvfp4 KV refused (crashes this model)" "crashes Qwen4-35B-A3B" \
  "$ROOT/$RECIPE" up --kv-dtype nvfp4 --dry-run

check_dry_run "--kv-dtype fp4_e4m3_block16 passthrough (Qwen4-native FP4 KV)" \
  "--kv-cache-dtype fp4_e4m3_block16" \
  -- "$ROOT/$RECIPE" up --kv-dtype fp4_e4m3_block16 --dry-run

check_dry_run "--kv-dtype fp8_e4m3 passthrough (middle fallback)" \
  "--kv-cache-dtype fp8_e4m3" \
  -- "$ROOT/$RECIPE" up --kv-dtype fp8_e4m3 --dry-run

check_dry_run "legacy day-0 image still reachable via --image" \
  "lmsysorg/sglang:qwen4" \
  -- "$ROOT/$RECIPE" up --image lmsysorg/sglang:qwen4 --dry-run

check_dry_run "--kv-dtype bf16 override (lossless fallback)" "--kv-cache-dtype bf16" \
  -- "$ROOT/$RECIPE" up --kv-dtype bf16 --dry-run

check_dry_run "--kv-dtype auto override" "--kv-cache-dtype auto" \
  -- "$ROOT/$RECIPE" up --kv-dtype auto --dry-run

check_dry_run "DFlash2 with custom image + ack prints the DFLASH command" \
  "--speculative-algorithm DFLASH" "RadixArk/Qwen4-35B-A3B-Dflash2" \
  "--speculative-dflash-block-size 8" "--speculative-draft-kv-cache-dtype bf16" \
  "--speculative-use-block-verification" \
  -- "$ROOT/$RECIPE" up --speculative dflash2 --image custom/img --ack-dflash2-taps --dry-run

check_absent "DFlash2 drops the NEXTN block" "NEXTN" \
  -- "$ROOT/$RECIPE" up --speculative dflash2 --image custom/img --ack-dflash2-taps --dry-run

echo
if [[ "$FAILURES" == "0" ]]; then
  echo "smoke-qwen4: all checks passed"
  exit 0
fi
echo "smoke-qwen4: $FAILURES check(s) FAILED"
exit 1
