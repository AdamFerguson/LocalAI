#!/usr/bin/env bash
# Hermetic smoke test for recipes/deploy-colab.sh — no colab CLI, no network,
# no GPU, no Google account.
# Layers:
#   1. bash -n syntax check
#   2. dry-run assertions (defaults: G4 / Qwen3-32B / session colab-serve
#      / port 8000 / ctx 32768 / memfrac 0.90 / seqs 256, the vllm serve line,
#      endpoint + teardown footer)
#   3. override behavior (--gpu incl. lowercase + H200 passthrough warning,
#      --model, --name, --vllm-arg, --env, --high-mem, --drive-cache, --forward)
#   4. refusal guards (unknown flag, empty --gpu, '#' in model)
#   5. Makefile wiring (RECIPES + test target)
# Exit code is non-zero if any check fails.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RECIPE="recipes/deploy-colab.sh"

FAILURES=0
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAILURES=$((FAILURES+1)); }

# --- 1. syntax ----------------------------------------------------------------
if bash -n "$ROOT/$RECIPE"; then pass "bash -n recipes/deploy-colab.sh"; else fail "bash -n recipes/deploy-colab.sh"; fi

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

check_dry_run "default dry-run (G4, Qwen3-32B, session colab-serve, verified defaults)" \
  "colab new -s colab-serve --gpu G4" "colab install -s colab-serve vllm" \
  "vllm serve Qwen/Qwen3-32B" "--served-model-name Qwen3-32B" \
  "--host 127.0.0.1" "--port 8000" "--gpu-memory-utilization 0.9" \
  "--max-model-len 32768" "--max-num-seqs 256" "/content/vllm-colab.log" \
  "http://127.0.0.1:8000/v1" "# teardown:" \
  -- "$ROOT/$RECIPE" up --dry-run

check_absent "default dry-run opens no tunnel plan" "ProxyCommand" \
  -- "$ROOT/$RECIPE" up --dry-run

check_dry_run "--forward adds the SSH tunnel plan (ProxyCommand bridge)" \
  "ProxyCommand" "--proxy-mode" "-L 8000:localhost:8000" \
  -- "$ROOT/$RECIPE" up --dry-run --forward

check_dry_run "--gpu H100 override" "--gpu H100" \
  -- "$ROOT/$RECIPE" up --dry-run --gpu H100

check_dry_run "--gpu h200 lowercased + passed through with the CLI-list warning" \
  "--gpu H200" "not in google-colab-cli" \
  -- "$ROOT/$RECIPE" up --dry-run --gpu h200

check_dry_run "--model override re-derives the served name" \
  "vllm serve Qwen/Qwen3-8B" "--served-model-name Qwen3-8B" \
  -- "$ROOT/$RECIPE" up --dry-run --model Qwen/Qwen3-8B

check_dry_run "--name override (session)" "-s my-session" \
  -- "$ROOT/$RECIPE" up --dry-run --name my-session

check_dry_run "--vllm-arg passthrough into the serve line" "--timeout 300" \
  -- "$ROOT/$RECIPE" up --dry-run --vllm-arg "--timeout 300"

check_dry_run "--env export lands on the remote serve line" "export HF_HUB_DISABLE_XET=1;" \
  -- "$ROOT/$RECIPE" up --dry-run --env HF_HUB_DISABLE_XET=1

check_dry_run "--high-mem reaches colab new" "colab new -s colab-serve --gpu G4 --high-mem" \
  -- "$ROOT/$RECIPE" up --dry-run --high-mem

check_dry_run "--drive-cache mounts Drive + points HF_HOME at it" \
  "colab drivemount -s colab-serve" "HF_HOME='/content/drive/MyDrive/hf-cache'" \
  -- "$ROOT/$RECIPE" up --dry-run --drive-cache

check_dry_run "--port override" "--port 9000" "http://127.0.0.1:9000/v1" \
  -- "$ROOT/$RECIPE" up --dry-run --port 9000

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

expect_fail "empty --gpu refused" "must not be empty" \
  "$ROOT/$RECIPE" up --gpu "" --dry-run

expect_fail "'#' in MODEL refused" "must not contain" \
  "$ROOT/$RECIPE" up --dry-run --model "bad#model"

# --- 4. Makefile wiring --------------------------------------------------------
if grep -qE '^RECIPES .*colab' "$ROOT/Makefile"; then
  pass "Makefile RECIPES includes colab"
else
  fail "Makefile RECIPES missing colab"
fi
if grep -q 'smoke-colab' "$ROOT/Makefile"; then
  pass "Makefile test target runs smoke-colab"
else
  fail "Makefile test target missing smoke-colab"
fi

echo
if (( FAILURES )); then
  echo "smoke-colab: $FAILURES check(s) FAILED"
  exit 1
fi
echo "smoke-colab: all checks passed"