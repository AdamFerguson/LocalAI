#!/usr/bin/env bash
# deploy-cascade3.sh — NVIDIA Nemotron-Labs Cascade-3 30B-A3B on a DGX Spark
# (SGLang chat server, agentic-coding specialist).
#
# WHAT THIS MODEL IS
# ------------------
# A 30B Mixture-of-Experts agentic-CODING model (31.58B total / ~3B activated
# per token), released 2026-12-18 under OpenMDW-1.1. Architecture
# NemotronHForCausalLM (model_type nemotron_h): 52 layers = 23 Mamba + 23 MoE
# + 6 attention; 128 routed experts (6 per token) + 1 shared; GQA 32Q/2KV,
# head_dim 128; vocab 131,072; config context limit 1,048,576. Thinking mode
# is the chat-template default (ChatML, <think> blocks); tool calls parse via
# qwen3_coder. NVIDIA-reported (not independently evaluated): Terminal-Bench
# 2.1 85.3, SWE-Verified 75.7, NL2Repo 55.6, CyberGym 74.5, SWE Pro V2 95.3.
# Peer check: it ties Qwen4-35B-A3B on Terminal-Bench 2.1 (85.3 vs 85.7) and
# beats it on NL2Repo (55.6 vs 51.7), while Qwen4 stays ahead on DeepSWE
# (61.8 vs 55.4) and Terminal-Bench 4.x. It is NOT a general reasoner
# (HLE-no-tools 15.4, below every comparison model) — route trivia/knowledge
# work elsewhere.
#
# ENGINE: SGLang (why not the card's vLLM command)
# ------------------------------------------------
# The model card's quick start is vLLM >=0.25.1 (with a nano_v3 reasoning
# parser plugin shipped in the checkpoint's scripts/ and the qwen3_coder tool
# parser). This recipe uses SGLang because: nemotron_h has been native in
# SGLang since 2025-10 (94 commits; actively maintained through 2026-12-15),
# the qwen3_coder tool detector and nemotron_3 reasoning parser are both
# in-tree, and this repo's proven Spark stack (qwen4 — the same hybrid
# Mamba-family shape) already runs SGLang on both boxes. The card's vLLM
# command is a documented fallback in the README (tested hardware there:
# H100/H200/GB200, NOT GB10 — same caveat as everything else here).
#
# CHECKPOINTS
# -----------
#   bf16 (default, ONLY option for now)
#       nvidia/Nemotron-Labs-Cascade-3-30B-A3B — ~63 GB on disk. The sole
#       first-party checkpoint. All 16 community quantizations at release
#       time are GGUF/MLX/oQ formats that SGLang cannot load.
#   nvfp4 / fp8 / gguf / mlx  ->  REFUSED with the math below. SGLang ships
#       nemotron_h_nvfp4_layout.py (the engine side is ready), but no vendor
#       NVFP4 checkpoint exists yet. When NVIDIA publishes one (their
#       "Inference Optimized Checkpoints" pattern), re-enable here and gate
#       on `verify` — the Qwen4 NVFP4-KV precedent (sglang #36806) says
#       verify-before-trust on SM121 regardless.
#   --model <repo> always overrides (any HF-loadable nemotron_h checkpoint).
#
# NO SPECULATIVE DECODING
# -----------------------
# The checkpoint ships NO MTP weights (config.json has no
# mtp_hybrid_override_pattern; SGLang's NemotronHForCausalLMMTP requires
# mtp.layers.* weights). Speed comes from the 3B-active design instead.
#
# IMAGE PIN
# ---------
# Default: lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d — arm64 +
# CUDA 13, already proven on the Sparks by the nemotron-decision recipe.
# KNOWN GAP (confirmed 2026-12-19): the "[Perf] nemotron_h: Precompile
# Mamba2 prefill kernels" commit (4852556f6, PR #51984, 2026-12-15 01:39
# UTC) landed ~1.7 h AFTER this pin's commit — without it, Mamba2 prefill
# kernels JIT-compile on demand, which shows up as recurring prefill stalls
# on variable-length agent prompts. lmsysorg's cu13 nightlies STOPPED at
# this pin (the rolling dev-cu13 tag carries the identical digest,
# sha256:04b1f2ec...), so NO published image has the fix: build from source
# at >= 4852556f6 (arm64, CUDA 13) or wait for the next published tag.
# Related open bug: #54201 (prefill CUDA-graph replay only at exact capture
# sizes). `verify` is the support gate.
#
# MEMORY & COEXISTENCE (arithmetic from published config, NOT measured)
# --------------------------------------------------------------------
#   * Weights: ~63 GB BF16.
#   * Attention KV is CHEAP: only 6 attention layers x 2 KV heads x 128
#     head_dim x (K+V) x bf16 ~= 6 KB/token -> a 1M-token context ~= 6 GB.
#   * Mamba state is PER-SEQUENCE (~23 layers, ssm_state_size 128): roughly
#     25-50 MB per sequence (bf16-f32) -> 16 concurrent seqs ~= 0.4-0.8 GB.
#   * Defaults: --mem-fraction-static 0.75 (~90 GB of a 128 GB box) = 63 GB
#     weights + ~27 GB pools; --max-running-requests 16; --max-total-tokens
#     pinned to 1048576 (pool determinism — the soern lesson); context
#     524288 default (NVIDIA publishes NO long-context scores; 1M is opt-in
#     via --ctx 1048576 on a dedicated box).
#   * Does NOT fit beside qwen4 @ 0.75 (~92 GB reserved) on one Spark.
#     Options: (a) dedicated node (cleanest); (b) REPLACE qwen4 — they are
#     peers on agentic coding, Cascade-3 is cheaper per token (3B active),
#     qwen4 keeps DeepSWE/TB4.x and the Apache license; (c) beside the
#     decision model's --lean sidecar (~14 GB): 63 + 14 = 77 GB leaves the
#     OS ~40 GB — workable, but compute cascade3's --memfrac against memory
#     FREE AT STARTUP, not total. check_memory refuses when the box is too
#     small; co-located runs need distinct --port (check_port enforces).
#
# SAMPLING & HARNESSES
# -------------------
# Card defaults: temperature 1.0, top_p 0.95, top_k disabled. Thinking is
# on by default via the chat template; instruct mode (enable_thinking=false)
# is a template kwarg, engine-dependent. NVIDIA evaluated with mini-swe-
# agent, Claude Code, OpenCode and OpenHands — point any OpenAI-compatible
# client at :PORT with model "nemotron-cascade-3".
#
# LICENSE: OpenMDW-1.1 (commercial use OK; attribution required).
#
# Usage:
#   ./deploy-cascade3.sh up                     # BF16 defaults (multi-agent safe)
#   ./deploy-cascade3.sh up --dry-run           # print the container command
#   ./deploy-cascade3.sh up --ctx 1048576       # full 1M context (dedicated box; unproven long-ctx)
#   ./deploy-cascade3.sh up --ssm-dtype float32 # card-recommended Mamba state precision
#   ./deploy-cascade3.sh up --memfrac 0.5 --port 30001   # sidecar profile
#   ./deploy-cascade3.sh status | logs | verify | down | diag | pool
#
# Env overrides: NAME, SERVED_NAME, PORT, IMAGE, MODEL, MEMFRAC, CTX,
# MAX_TOTAL_TOKENS, MAX_RUNNING, KV_DTYPE, SSM_DTYPE, TOOL_PARSER,
# REASONING_PARSER, OOM_SCORE_ADJ, WAIT, METRICS
set -euo pipefail

NAME="${NAME:-cascade3}"
SERVED_NAME="${SERVED_NAME:-nemotron-cascade-3}"
PORT="${PORT:-30000}"
IMAGE="${IMAGE:-lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d}"
MODEL="${MODEL:-nvidia/Nemotron-Labs-Cascade-3-30B-A3B}"
DEFAULT_MODEL="nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
CHECKPOINT="${CHECKPOINT:-bf16}"
MEMFRAC="${MEMFRAC:-0.75}"
CTX="${CTX:-524288}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-1048576}"   # "" to unpin (auto sizing)
MAX_RUNNING="${MAX_RUNNING:-16}"
KV_DTYPE="${KV_DTYPE:-auto}"
SSM_DTYPE="${SSM_DTYPE:-bfloat16}"
TOOL_PARSER="${TOOL_PARSER:-qwen3_coder}"
REASONING_PARSER="${REASONING_PARSER:-nemotron_3}"
OOM_SCORE_ADJ="${OOM_SCORE_ADJ:--900}"
WAIT="${WAIT:-900}"
METRICS="${METRICS:-1}"
EXTRA_ENV=()
DRY_RUN=0

if [[ -n "${SUDO_USER:-}" && "$SUDO_USER" != "root" ]]; then
  CACHE="${CACHE:-$(getent passwd "$SUDO_USER" | cut -d: -f6)/.cache}"
else
  CACHE="${CACHE:-$HOME/.cache}"
fi

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
usage() { awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$0"; }

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then usage; exit 0; fi
CMD="${1:-up}"
[[ $# -gt 0 ]] && shift || true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)             DRY_RUN=1 ;;
    --checkpoint)          CHECKPOINT="$2"; shift ;;
    --model)               MODEL="$2"; shift ;;
    --port)                PORT="$2"; shift ;;
    --name)                NAME="$2"; shift ;;
    --image)               IMAGE="$2"; shift ;;
    --memfrac)             MEMFRAC="$2"; shift ;;
    --ctx)                 CTX="$2"; shift ;;
    --max-total-tokens)    MAX_TOTAL_TOKENS="$2"; shift ;;
    --max-running-requests) MAX_RUNNING="$2"; shift ;;
    --kv-dtype)            KV_DTYPE="$2"; shift ;;
    --ssm-dtype)           SSM_DTYPE="$2"; shift ;;
    --tool-parser)         TOOL_PARSER="$2"; shift ;;
    --reasoning-parser)    REASONING_PARSER="$2"; shift ;;
    --oom-score-adj)       OOM_SCORE_ADJ="$2"; shift ;;
    --env)                 EXTRA_ENV+=("$2"); shift ;;
    --wait)                WAIT="$2"; shift ;;
    --no-metrics)          METRICS=0 ;;
    -h|--help)             usage; exit 0 ;;
    *) die "unknown flag: $1 (try --help)" ;;
  esac
  shift
done

case "$CHECKPOINT" in
  bf16) ;;
  nvfp4|fp8|gguf|mlx|mxfp4|awq|gptq)
    die "--checkpoint $CHECKPOINT is refused: no vendor quantized checkpoint of Cascade-3 exists yet (all 16 community quants at release are GGUF/MLX/oQ — SGLang cannot load them). SGLang's nemotron_h NVFP4 layout is ready; re-enable when NVIDIA publishes one, then gate on 'verify'. Use --model <repo> for any HF-loadable nemotron_h checkpoint." ;;
  *) die "--checkpoint must be bf16 (got '$CHECKPOINT')" ;;
esac

if (( CTX > 524288 )); then
  log "NOTE: ctx ${CTX} exceeds the 524288 default — NVIDIA publishes NO long-context scores for Cascade-3 and the config limit (1048576) is unproven on GB10. Attention KV is cheap (~6 KB/token) but validate long-context behavior on your own work before trusting it."
fi
if [[ "$SSM_DTYPE" != "float32" ]]; then
  log "NOTE: the card's vLLM recipe recommends a float32 Mamba state cache; this recipe defaults to ${SSM_DTYPE} (repo precedent, lighter). If long-horizon agentic sessions show drift, retry with --ssm-dtype float32 (~2x state memory; still small per sequence)."
fi

# ---------- preflight helpers ----------
have_docker() { command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; }

is_up()      { docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$NAME"; }
ready()      {
  curl -sf -m 3 "http://127.0.0.1:${PORT}/health"   >/dev/null 2>&1 && return 0
  curl -sf -m 3 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && return 0
  return 1
}
dump_logs()  { docker logs --tail "${1:-80}" "$NAME" 2>&1 || true; }

check_port() {
  if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":${PORT}\$"; then
    die "port ${PORT} already in use (pick another with --port; co-located runs need distinct ports)"
  fi
}

check_memory() {
  # BF16 weights ~63 GB -> want >= 72 GiB total (weights + pools + OS).
  # (Arithmetic from the checkpoint size, not a measurement on GB10.)
  local total
  total=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}') || total=""
  [[ -z "$total" ]] && return 0
  if [[ "$MODEL" == "$DEFAULT_MODEL" ]] && (( total < 72 )); then
    die "BF16 Cascade-3 needs >= 72 GiB (weights ~63 GB + pools + OS); this box has ${total} GiB — no vendor quantized checkpoint exists yet (see --checkpoint refusal)"
  fi
  local headroom
  headroom=$(python3 -c "print(int(${total} * (1 - ${MEMFRAC})))" 2>/dev/null)
  if [[ -n "$headroom" ]] && (( headroom < 12 )); then
    die "mem-fraction ${MEMFRAC} leaves only ${headroom} GiB of ${total} GiB for OS + services — lower --memfrac (co-located runs: compute against memory FREE AT STARTUP, see header)"
  fi
  log "memory: ${total} GiB total, mem-fraction ${MEMFRAC} -> ~${headroom} GiB estimated OS + service headroom (formula; verify with free -g under load)"
}

check_image_arch() {
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    log "pulling $IMAGE (arm64 manifest required on GB10)"
    docker pull "$IMAGE" >/dev/null
  fi
  local arch
  arch=$(docker image inspect -f '{{.Architecture}}' "$IMAGE" 2>/dev/null || echo unknown)
  if [[ "$arch" != "arm64" && "$arch" != "aarch64" ]]; then
    die "image architecture is '$arch', not arm64 — GB10 is aarch64. Use an arm64 nightly manifest (the pinned tag has one; confirmed on Docker Hub)."
  fi
  log "image arch: $arch"
}

# ---------- command builder ----------
build_run_args() {
  RUN_ARGS=(run -d --name "$NAME" --restart unless-stopped
    --gpus all --network host --ipc host --shm-size 16g
    --ulimit memlock=-1 --ulimit stack=67108864
    --oom-score-adj "$OOM_SCORE_ADJ"
    -e MAX_JOBS=4
    -e HF_HUB_DISABLE_XET=1
    -v "$CACHE:/root/.cache")
  if (( ${#EXTRA_ENV[@]} )); then
    local kv
    for kv in "${EXTRA_ENV[@]}"; do RUN_ARGS+=(-e "$kv"); done
  fi
}

build_server_args() {
  # nemotron_h is native in SGLang (no --trust-remote-code needed; the
  # checkpoint's auto_map files are for transformers/vLLM). Parsers:
  # qwen3_coder tool detector + nemotron_3 reasoning parser, both in-tree.
  SRV_ARGS=(python3 -m sglang.launch_server
    --model-path "$MODEL"
    --served-model-name "$SERVED_NAME"
    --tp 1
    --host 0.0.0.0
    --port "$PORT"
    --context-length "$CTX"
    --max-running-requests "$MAX_RUNNING"
    --mem-fraction-static "$MEMFRAC"
    --kv-cache-dtype "$KV_DTYPE"
    --mamba-ssm-dtype "$SSM_DTYPE"
    --tool-call-parser "$TOOL_PARSER")
  [[ -n "$REASONING_PARSER" ]] && SRV_ARGS+=(--reasoning-parser "$REASONING_PARSER")
  [[ -n "$MAX_TOTAL_TOKENS" ]] && SRV_ARGS+=(--max-total-tokens "$MAX_TOTAL_TOKENS")
  # LiteLLM cache-read counting: SGLang only populates
  # usage.prompt_tokens_details.cached_tokens with this flag (default off;
  # gated in the serving usage processor). Server-level arg — model-independent.
  SRV_ARGS+=(--enable-cache-report)
  (( METRICS )) && SRV_ARGS+=(--enable-metrics)
  # Explicit return: the (( METRICS )) line above is last and returns 1 when
  # metrics are off — set -e would kill the caller mid-up.
  return 0
}

# ---------- subcommands ----------
cmd_up() {
  build_run_args
  build_server_args

  if (( DRY_RUN )); then
    echo "docker $(printf '%q ' "${RUN_ARGS[@]}") $IMAGE $(printf '%q ' "${SRV_ARGS[@]}")"
    return 0
  fi

  have_docker || die "docker daemon not reachable (on a Spark try: sudo docker ...)"
  check_port
  check_memory
  check_image_arch

  if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    log "removing existing container $NAME"
    docker rm -f "$NAME" >/dev/null
  fi

  log "starting $NAME (model=$MODEL port=$PORT memfrac=$MEMFRAC ctx=$CTX pool=${MAX_TOTAL_TOKENS:-auto})"
  docker "${RUN_ARGS[@]}" "$IMAGE" "${SRV_ARGS[@]}" >/dev/null
  log "host networking: no PORTS entry in 'docker ps' is expected; the server binds 0.0.0.0:${PORT} on this host"

  sleep 3
  if ! is_up; then
    dump_logs 60 >&2
    die "container exited immediately — see logs above"
  fi

  if (( WAIT > 0 )); then
    local t0=$SECONDS last_note=0 tail_line
    log "waiting up to ${WAIT}s (cold start downloads ~63 GB BF16 weights, then loads + compiles Mamba2 kernels)"
    while (( SECONDS - t0 < WAIT )); do
      if ready; then
        log "ready after $((SECONDS - t0))s"
        break
      fi
      if ! is_up; then
        dump_logs 60 >&2
        die "container exited during startup — see logs above"
      fi
      if (( SECONDS - t0 - last_note >= 60 )); then
        last_note=$((SECONDS - t0))
        tail_line=$(dump_logs 1 | tail -1 | tr -s ' ' | cut -c1-140)
        log "still starting (${last_note}s) — last log: ${tail_line:-<empty>}"
      fi
      sleep 5
    done
    if ! ready; then
      log "WARN: not ready after ${WAIT}s — last 80 log lines:"
      dump_logs 80 >&2
      log "run '$0 diag' for the full picture, or '$0 logs' to follow live"
    fi
  fi

  log "chat API on :${PORT} (model '${SERVED_NAME}') — run '$0 verify' for the tool-call + reasoning gate"
  cmd_pool || true
}

cmd_pool() {
  docker logs "$NAME" 2>&1 | grep -aoE 'max_total_num_tokens=[0-9]+|context_length=[0-9]+|#tokens: [0-9]+' | tail -3 || true
  echo "note: attention KV is cheap here (~6 KB/token; 6 attention layers, 2 KV heads); the per-sequence Mamba state (~25-50 MB x --max-running-requests) and --max-total-tokens pin bound concurrency"
}

cmd_status() {
  docker ps -a --filter "name=^${NAME}$" --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}' || true
  if ready; then
    echo "ready: serving '${SERVED_NAME}' on 127.0.0.1:${PORT}"
  elif is_up; then
    echo "starting/not ready on :${PORT} — run '$0 diag'"
  else
    echo "not running"
  fi
  cmd_pool || true
}

cmd_diag() {
  echo "== container =="
  docker ps -a --filter "name=^${NAME}$" --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}' 2>/dev/null || true
  docker inspect -f 'status={{.State.Status}} started={{.State.StartedAt}} restarts={{.RestartCount}} exit={{.State.ExitCode}}' "$NAME" 2>/dev/null \
    || echo "(no container named $NAME)"
  echo
  echo "== listener on :${PORT} (host namespace) =="
  if command -v ss >/dev/null 2>&1; then
    ss -ltnp 2>/dev/null | grep ":${PORT}" || echo "nothing listening on ${PORT}"
  else
    echo "(ss not available)"
  fi
  echo
  echo "== http =="
  printf 'GET /health    -> '; curl -s -m 5 -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:${PORT}/health" || echo "  (no response)"
  printf 'GET /v1/models -> '; curl -s -m 5 -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:${PORT}/v1/models" || echo "  (no response)"
  echo
  echo "== last 40 lines =="
  dump_logs 40
}

cmd_logs() { docker logs -f --tail 120 "$NAME"; }

cmd_verify() {
  # Real end-to-end gate: served name, a forced tool call (qwen3_coder
  # parsing), and a thinking-mode completion (nemotron_3 separation).
  local base="http://127.0.0.1:${PORT}" resp code payload

  printf 'GET /v1/models contains %s -> ' "$SERVED_NAME"
  resp=$(curl -sS -m 10 "$base/v1/models" 2>/dev/null) || { die "verify: /v1/models unreachable — is the server up on :${PORT}? run '$0 diag'"; }
  if [[ "$resp" == *"$SERVED_NAME"* ]]; then echo "PASS"; else echo "FAIL"; echo "$resp" | head -c 400; die "verify: served name not found"; fi

  printf 'tool-call round-trip (qwen3_coder) -> '
  resp=$(curl -sS -m 180 "$base/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "model": "'"${SERVED_NAME}"'",
    "messages": [{"role":"user","content":"What is the weather in Tokyo right now? Use the get_weather tool."}],
    "tools": [{"type":"function","function":{"name":"get_weather","description":"Get current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
    "temperature": 0, "max_tokens": 256
  }' 2>/dev/null) || { echo "FAIL"; die "verify: chat request failed"; }
  code=$?
  if [[ "$resp" == *'"tool_calls"'* && "$resp" == *"get_weather"* ]]; then
    echo "PASS"
  else
    echo "FAIL (no parsed tool_calls — check the qwen3_coder parser and the raw response below)"
    echo "$resp" | python3 -m json.tool 2>/dev/null | head -40 || echo "$resp" | head -c 600
    die "verify: tool-call parsing failed"
  fi

  printf 'thinking-mode completion -> '
  resp=$(curl -sS -m 180 "$base/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "model": "'"${SERVED_NAME}"'",
    "messages": [{"role":"user","content":"Name one cause of a failing CI pipeline. Think briefly."}],
    "temperature": 0, "max_tokens": 512
  }' 2>/dev/null) || { echo "FAIL"; die "verify: chat request failed"; }
  if echo "$resp" | python3 -c '
import json, sys
d = json.load(sys.stdin)
m = d["choices"][0]["message"]
reasoning = m.get("reasoning_content") or ""
content = m.get("content") or ""
ok = bool(reasoning.strip()) or ("<think>" in content or len(content.strip()) > 40)
print("PASS (reasoning_content present)" if reasoning.strip() else ("PASS (think inline in content)" if "<think>" in content else "WARN"))
sys.exit(0 if ok else 1)
' 2>/dev/null; then
    :
  else
    echo "WARN: neither reasoning_content nor <think> separation detected — inspect below; if reasoning is mangled, retry with --reasoning-parser '' (thinking stays inline, still usable)"
    echo "$resp" | python3 -m json.tool 2>/dev/null | head -30 || echo "$resp" | head -c 400
  fi
  log "verify complete — sampling per the card: temperature 1.0, top_p 0.95 (this gate uses 0 for determinism)"
}

cmd_down() {
  if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    docker rm -f "$NAME" >/dev/null && log "stopped $NAME"
  else
    log "$NAME not present"
  fi
}

case "$CMD" in
  up)     cmd_up ;;
  down)   cmd_down ;;
  logs)   cmd_logs ;;
  status) cmd_status ;;
  diag)   cmd_diag ;;
  verify) cmd_verify ;;
  pool)   cmd_pool ;;
  *)      usage; die "unknown command: $CMD" ;;
esac
