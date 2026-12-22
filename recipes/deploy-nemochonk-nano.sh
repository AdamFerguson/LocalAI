#!/usr/bin/env bash
# deploy-nemochonk-nano.sh — Mistral 5 Nano "NemoChonk" 95B-A7B Preview on a
# DGX Spark (GB10) with vLLM. FIRST vLLM recipe in this repo — see ENGINE.
#
# WHAT THIS MODEL IS
# ------------------
# "Mistral 5 Nano Preview" (mistralai/NemoChonk-Nano-95B-A7B-Preview, released
# 2026-12-17, jointly pretrained with NVIDIA via the Nemotron Coalition):
# 95.2B total / 6.7B active MoE, NATIVE MXFP4 (routed experts MXFP4, dense
# layers MXFP8, BF16 linear attention). Architecture: Gated DeltaProduct
# linear attention interleaved with sparse multi-query attention; 512 routed
# experts (top-10) + 1 shared; shortcut MoE; BUILT-IN 3-token MTP head
# (speculative decoding ships IN the checkpoint); 1M-token context; multimodal
# (text + image in, text out); n4-v6 tokenizer (~262k vocab) with Mistral's
# consolidated params.json/tekken.json layout (not a stock HF config.json).
# Reasoning effort is per-request: low / high (default) / max — thinking
# CANNOT be turned off. Benchmarks (Artificial Analysis, max effort — vendor
# reported): Intelligence Index 35.6 (vs Inkling 2 Small 30.7, Qwen4-35B-A3B
# 24.7); Terminal-Bench 4.1 32.8 (vs Qwen4 21.2, Cascade-3 18.5); Cyber
# Index 64.4. "Small enough to serve on a single GPU" per the card (1x H100
# or H200) — a 128 GB Spark has room.
#
# ENGINE: vLLM (why not SGLang, why not the forks)
# ------------------------------------------------
# * SGLang: NO support merged — PRs #59290/#59465/#60501 all open as of
#   2026-12-22. Revisit this recipe's engine when one merges.
# * Upstream vLLM: #75326 (Nano+Flash model support) MERGED 2026-12-18 and
#   #75682 (DGX Spark + RTX Blackwell) MERGED 2026-12-19. recipes.vllm.ai
#   carries a TESTED GB10 cell: at commit ca8a384c54, driver 620.73.04 —
#   text, images, high/max reasoning, streaming, auto+required tool calls,
#   JSON-schema output, 229K-token prompts and two concurrent 120K prompts;
#   GSM8K 97.4%; KV ~2.2M tokens; context capped at 262,144 because "at this
#   memory setting, the full 1M-token context leaves too little for the KV
#   cache". That cell is community/vendor-verified, not re-measured here.
# * Mistral's vLLM fork (card's "reference implementation") + community
#   SM121 patches = the tonyd2wild recipe: the ONLY public route with a
#   1,048,575-token prompt pass on one Spark, and the fastest numbers
#   (E32 online-INT4: 71.5 tok/s 1-user MTP3, 90.8 aggregate 4-user) — but
#   E32 trades quality (94.53% top-1 agreement vs stock) and it runs the
#   FORK on driver R580 with --mm-encoder-attn-backend TORCH_SDPA. It is the
#   documented alternative when you need stock-weight 1M context or an
#   older driver; see README.
# * llama.cpp: arch + MTP PRs merged, official GGUF exists, but "Not run on
#   a Spark yet" — unverified on GB10.
#
# DRIVER PREREQUISITE (READ THIS FIRST)
# -------------------------------------
# vLLM's CUDA 13.2 wheels need an R595+ NVIDIA driver to load their MoE
# kernels on GB10 — DGX OS ships R580. On an old driver the failure signature
# is: "CUDA error: the provided PTX was compiled with an unsupported
# toolchain" (DGX Spark GB10, sm120). recipes.vllm.ai tested 620.73.04.
# check_driver below refuses < R595 with these instructions. The tonyd2wild
# fork route is the R580 fallback (CUDA 13.0-compatible build + SDPA vision).
#
# CHECKPOINT / QUANTS
# -------------------
# Default: the OFFICIAL mistralai checkpoint (stock MXFP4/MXFP8 — lossless,
# ~63.3 GB across four shards; ~59.8 GiB resident with MTP per tonyd2wild's
# measurements). Community variants exist (sojufx NVFP4 repack ~66.2 GB —
# NOT bit-exact; unsloth/ggml GGUFs — llama.cpp only; 237 quants in the HF
# tree) — usable via --model <repo> at your own risk; none is vendor-verified
# on GB10 in this repo.
#
# MEMORY & TOPOLOGY (arithmetic + community measurements, not ours)
# -----------------------------------------------------------------
#   * One Spark, TP=1: weights ~59.8 GiB (MTP on). --gpu-memory-utilization
#     0.75 (tonyd2wild's proven Spark value) leaves ~30 GB of the unified
#     memory for the OS; vLLM then sizes the KV pool from what remains
#     (their E32 variant measured a 5.1-5.4M-token pool at GMU 0.75; the
#     upstream recipes.vllm.ai Spark cell reported ~2.2M at its setting —
#     `pool` shows what YOUR box actually gets).
#   * Context: default 262144 = the upstream Spark-verified cap. --ctx
#     1048576 is opt-in and warns: stock-weight 1M on Spark is UNPROVEN
#     (the public 1M passes are tonyd2wild's E32 online-INT4 variant).
#   * Does NOT fit beside qwen4 @ 0.75 (~92 GB reserved) or cascade3-BF16
#     (~63 GB weights) on one 128 GB Spark. Dedicated node, or replace.
#     (Bench note: NemoChonk currently out-scores both qwen4 and Cascade-3
#     on the agentic suites above — fleet placement is your call.)
#   * TWO Sparks = REPLICAS, not TP: the model fits one node with room;
#     TP2 adds sync overhead for zero capacity gain (contrast: H100-80GB
#     needs TP2 per recipes.vllm.ai). Run two containers on distinct ports
#     (or boxes) behind the LiteLLM gateway.
#
# SAMPLING & REASONING (per the card + recipes.vllm.ai)
# -----------------------------------------------------
#   temperature=1.0, top_p=1.0, min_p=0.005 — and the SERVER DOES NOT APPLY
#   min_p BY DEFAULT: send it with every request (raw JSON field "min_p";
#   OpenAI SDK clients use extra_body={"min_p": 0.005}).
#   reasoning_effort: "low" | "high" (default) | "max" — other values are
#   rejected; thinking cannot be disabled.
#
# LICENSE: Mistral 5 Ecosystem Open-Weight License (modified MIT; commercial
# and non-commercial use OK; Model-as-a-Service businesses or organizations
# with >$1B annual revenue need a separate agreement with Mistral).
#
# Usage:
#   ./deploy-nemochonk-nano.sh up                     # stock weights, 262K ctx, MTP 3, GMU 0.75
#   ./deploy-nemochonk-nano.sh up --dry-run           # print the container command
#   ./deploy-nemochonk-nano.sh up --ctx 1048576       # 1M opt-in (unproven on stock weights — warns)
#   ./deploy-nemochonk-nano.sh up --no-spec           # without the built-in MTP head
#   ./deploy-nemochonk-nano.sh up --memfrac 0.85      # more KV, less OS headroom (caution)
#   ./deploy-nemochonk-nano.sh status | logs | verify | down | diag | pool
#
# Env overrides: NAME, SERVED_NAME, PORT, IMAGE, MODEL, MEMFRAC (gpu-memory-
# utilization), CTX, MAX_SEQS, BATCHED_TOKENS, MTP_TOKENS, OOM_SCORE_ADJ,
# WAIT, METRICS
set -euo pipefail

NAME="${NAME:-nemochonk-nano}"
SERVED_NAME="${SERVED_NAME:-nemochonk-nano}"
PORT="${PORT:-30000}"
# Commit-pinned nightly (2026-12-22, arm64+amd64) — postdates both merges
# (#75326 model support 2026-12-18, #75682 DGX Spark 2026-12-19).
IMAGE="${IMAGE:-vllm/vllm-openai:nightly-fc6955592016cc3ab267446c9613936ef35e7823}"
MODEL="${MODEL:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
MEMFRAC="${MEMFRAC:-0.75}"          # vLLM --gpu-memory-utilization
CTX="${CTX:-262144}"                # upstream Spark-verified cap
MAX_SEQS="${MAX_SEQS:-256}"
BATCHED_TOKENS="${BATCHED_TOKENS:-8192}"
MTP_TOKENS="${MTP_TOKENS:-3}"       # 0 disables (checkpoint's built-in MTP head)
OOM_SCORE_ADJ="${OOM_SCORE_ADJ:--900}"
WAIT="${WAIT:-1200}"                # ~63 GB download + sparse-MQA kernel compile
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
    --dry-run)          DRY_RUN=1 ;;
    --model)            MODEL="$2"; shift ;;
    --port)             PORT="$2"; shift ;;
    --name)             NAME="$2"; shift ;;
    --image)            IMAGE="$2"; shift ;;
    --memfrac)          MEMFRAC="$2"; shift ;;
    --ctx)              CTX="$2"; shift ;;
    --max-seqs)         MAX_SEQS="$2"; shift ;;
    --batched-tokens)   BATCHED_TOKENS="$2"; shift ;;
    --no-spec)          MTP_TOKENS=0 ;;
    --mtp-tokens)       MTP_TOKENS="$2"; shift ;;
    --oom-score-adj)    OOM_SCORE_ADJ="$2"; shift ;;
    --env)              EXTRA_ENV+=("$2"); shift ;;
    --wait)             WAIT="$2"; shift ;;
    --no-metrics)       METRICS=0 ;;
    -h|--help)          usage; exit 0 ;;
    *) die "unknown flag: $1 (try --help)" ;;
  esac
  shift
done

if (( CTX > 262144 )); then
  log "WARN: ctx ${CTX} exceeds the upstream Spark-verified cap (262144). Stock-weight 1M on GB10 is UNPROVEN — the public 1M-context passes are tonyd2wild's E32 online-INT4 variant (94.5% top-1 agreement trade-off). At 1M the KV pool may starve; watch 'pool' and the startup log."
fi
if (( MTP_TOKENS > 0 )) && (( MTP_TOKENS != 3 )); then
  log "NOTE: MTP ${MTP_TOKENS} — tonyd2wild measured 3 FASTER than 4 on GB10 (71.5/90.8 vs 70.0/77.8 tok/s)."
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

check_driver() {
  # vLLM's CUDA 13.2 wheels need R595+ for their MoE kernels on GB10
  # (recipes.vllm.ai; DGX OS ships R580). Failure signature on old drivers:
  # "CUDA error: the provided PTX was compiled with an unsupported toolchain".
  local dv=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    dv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  fi
  if [[ -z "$dv" ]]; then
    log "WARN: cannot read the driver version (nvidia-smi) — skipping the R595+ check; if startup dies with 'unsupported toolchain' PTX errors, that is why"
    return 0
  fi
  local major="${dv%%.*}"
  if [[ "$major" =~ ^[0-9]+$ ]] && (( major < 595 )); then
    die "NVIDIA driver ${dv} is older than R595: vLLM's CUDA 13.2 wheels cannot load their MoE kernels on GB10 ('provided PTX was compiled with an unsupported toolchain'). Update the driver (recipes.vllm.ai tested 620.73.04), or use the tonyd2wild fork recipe (runs on R580 with --mm-encoder-attn-backend TORCH_SDPA) — see the README section."
  fi
  log "driver: ${dv} (>= R595 required for the upstream image's MoE kernels on GB10)"
}

check_memory() {
  # Stock weights ~59.8 GiB resident (MTP on, tonyd2wild measurement) + KV
  # pool + OS. GMU 0.75 of 128 GB leaves ~30 GB outside the engine.
  local total
  total=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}') || total=""
  [[ -z "$total" ]] && return 0
  if (( total < 80 )); then
    die "stock NemoChonk weights are ~60 GiB resident — this box has ${total} GiB; use a 128 GB Spark (or a smaller variant via --model at your own risk)"
  fi
  local headroom
  headroom=$(python3 -c "print(int(${total} * (1 - ${MEMFRAC})))" 2>/dev/null)
  if [[ -n "$headroom" ]] && (( headroom < 12 )); then
    die "gpu-memory-utilization ${MEMFRAC} leaves only ${headroom} GiB of ${total} GiB for OS + services — lower --memfrac (0.75 is the community-proven Spark value)"
  fi
  log "memory: ${total} GiB total, gpu-memory-utilization ${MEMFRAC} -> ~${headroom} GiB outside the engine budget (vLLM sizes the KV pool from the remainder; 'pool' shows what you get)"
}

check_image_arch() {
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    log "pulling $IMAGE (arm64 manifest required on GB10)"
    docker pull "$IMAGE" >/dev/null
  fi
  local arch
  arch=$(docker image inspect -f '{{.Architecture}}' "$IMAGE" 2>/dev/null || echo unknown)
  if [[ "$arch" != "arm64" && "$arch" != "aarch64" ]]; then
    die "image architecture is '$arch', not arm64 — GB10 is aarch64. The pinned nightly-fc695559 tag has an arm64 manifest (confirmed on Docker Hub 2026-12-22); alternatives: nightly, nightly-aarch64, cu135-nightly."
  fi
  log "image arch: $arch"
}

# ---------- command builder ----------
build_run_args() {
  # --privileged + --ipc host mirror the recipes.vllm.ai verified docker
  # invocation; --network host keeps the repo's port convention (no -p).
  RUN_ARGS=(run -d --name "$NAME" --restart unless-stopped
    --gpus all --privileged --ipc host --network host
    --ulimit memlock=-1 --ulimit stack=67108864
    --oom-score-adj "$OOM_SCORE_ADJ"
    -e HF_HUB_DISABLE_XET=1
    -v "$CACHE:/root/.cache")
  if (( ${#EXTRA_ENV[@]} )); then
    local kv
    for kv in "${EXTRA_ENV[@]}"; do RUN_ARGS+=(-e "$kv"); done
  fi
}

build_server_args() {
  # Flag set mirrors recipes.vllm.ai's upstream-nightly command (the card's
  # fork-specific --config-format/--load-format are NOT upstream flags —
  # nightly handles the params.json/tekken.json layout natively since
  # #75326 merged).
  SRV_ARGS=("$MODEL"
    --served-model-name "$SERVED_NAME"
    --tokenizer-mode mistral
    --reasoning-parser mistral
    --tool-call-parser mistral
    --enable-auto-tool-choice
    --tensor-parallel-size 1
    --host 0.0.0.0
    --port "$PORT"
    --gpu-memory-utilization "$MEMFRAC"
    --max-model-len "$CTX"
    --max-num-seqs "$MAX_SEQS"
    --max-num-batched-tokens "$BATCHED_TOKENS")
  if (( MTP_TOKENS > 0 )); then
    SRV_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}")
  fi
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
  check_driver
  check_memory
  check_image_arch

  if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    log "removing existing container $NAME"
    docker rm -f "$NAME" >/dev/null
  fi

  log "starting $NAME (model=$MODEL port=$PORT gmu=$MEMFRAC ctx=$CTX mtp=${MTP_TOKENS:-off} seqs=$MAX_SEQS)"
  docker "${RUN_ARGS[@]}" "$IMAGE" "${SRV_ARGS[@]}" >/dev/null
  log "host networking: no PORTS entry in 'docker ps' is expected; the server binds 0.0.0.0:${PORT} on this host"

  sleep 3
  if ! is_up; then
    dump_logs 60 >&2
    die "container exited immediately — see logs above (driver/PTX errors? see the DRIVER PREREQUISITE header)"
  fi

  if (( WAIT > 0 )); then
    local t0=$SECONDS last_note=0 tail_line
    log "waiting up to ${WAIT}s (cold start downloads ~63 GB, then compiles sparse-MQA kernels + captures graphs)"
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

  log "chat API on :${PORT} (model '${SERVED_NAME}') — send min_p 0.005 + reasoning_effort with every request; run '$0 verify' for the 4-stage gate"
  cmd_pool || true
}

cmd_pool() {
  docker logs "$NAME" 2>&1 | grep -aoE 'GPU KV cache size: [0-9,]+ tokens|Maximum concurrency for [0-9,]+ tokens per request: [0-9.]+x' | tail -3 || true
  echo "note: stock weights ~59.8 GiB resident (MTP on); GMU 0.75 leaves ~30 GB for the OS on a 128 GB Spark. Community reference points (tonyd2wild, GB10): E32 variant 5.1-5.4M-token pool at GMU 0.75; upstream recipes.vllm.ai Spark cell ~2.2M at 262K cap."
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
  # 4-stage gate (mirrors the muse recipe): served name, reasoning+min_p
  # completion, tool-call round-trip, and one image. The image stage
  # soft-fails when the box has no internet (it fetches a public URL).
  local base="http://127.0.0.1:${PORT}" resp

  printf 'stage 1/4 GET /v1/models contains %s -> ' "$SERVED_NAME"
  resp=$(curl -sS -m 10 "$base/v1/models" 2>/dev/null) || { die "verify: /v1/models unreachable — is the server up on :${PORT}? run '$0 diag'"; }
  if [[ "$resp" == *"$SERVED_NAME"* ]]; then echo "PASS"; else echo "FAIL"; echo "$resp" | head -c 400; die "verify: served name not found"; fi

  printf 'stage 2/4 reasoning completion (effort=high, min_p=0.005) -> '
  resp=$(curl -sS -m 300 "$base/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "model": "'"${SERVED_NAME}"'",
    "messages": [{"role":"user","content":"How many primes are there below 100? Answer with the number only."}],
    "reasoning_effort": "high", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "max_tokens": 512
  }' 2>/dev/null) || { echo "FAIL"; die "verify: chat request failed"; }
  if echo "$resp" | python3 -c '
import json, sys
d = json.load(sys.stdin)
m = d["choices"][0]["message"]
ok = bool((m.get("content") or "").strip())
sys.exit(0 if ok else 1)
' 2>/dev/null; then
    echo "PASS"
    echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("        answer:", (d["choices"][0]["message"].get("content") or "")[:120])' 2>/dev/null || true
  else
    echo "FAIL"; echo "$resp" | head -c 500; die "verify: empty completion"
  fi

  printf 'stage 3/4 tool-call round-trip (mistral parser) -> '
  resp=$(curl -sS -m 300 "$base/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "model": "'"${SERVED_NAME}"'",
    "messages": [{"role":"user","content":"What is the weather in Tokyo right now? Use the get_weather tool."}],
    "tools": [{"type":"function","function":{"name":"get_weather","description":"Get current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
    "tool_choice": "auto", "reasoning_effort": "low", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "max_tokens": 512
  }' 2>/dev/null) || { echo "FAIL"; die "verify: tool-call request failed"; }
  if [[ "$resp" == *'"tool_calls"'* && "$resp" == *"get_weather"* ]]; then
    echo "PASS"
  else
    echo "FAIL (no parsed tool_calls — raw response below)"; echo "$resp" | head -c 600; die "verify: tool-call parsing failed"
  fi

  printf 'stage 4/4 image round-trip -> '
  resp=$(curl -sS -m 300 "$base/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "model": "'"${SERVED_NAME}"'",
    "messages": [{"role":"user","content":[
      {"type":"text","text":"In one sentence: what does this image show?"},
      {"type":"image_url","image_url":{"url":"https://huggingface.co/datasets/patrickvonplaten/random_img/resolve/main/europe.png"}}
    ]}],
    "reasoning_effort": "low", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "max_tokens": 256
  }' 2>/dev/null) || { echo "WARN (request failed — no internet on this box? the image stage is soft)"; return 0; }
  if echo "$resp" | python3 -c '
import json, sys
d = json.load(sys.stdin)
if "error" in d: sys.exit(1)
ok = bool((d["choices"][0]["message"].get("content") or "").strip())
sys.exit(0 if ok else 1)
' 2>/dev/null; then
    echo "PASS"
  else
    echo "WARN (image stage soft-failed — vision backend or network issue; text/reasoning/tools already passed)"
    echo "$resp" | head -c 400
  fi
  log "verify complete — sampling per the card: temperature 1.0, top_p 1.0, min_p 0.005 (send min_p on EVERY request; the server does not apply it by default)"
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
