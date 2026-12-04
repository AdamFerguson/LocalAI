#!/usr/bin/env bash
# deploy-qwen4.sh — Qwen4-35B-A3B on a DGX Spark (GB10) with SGLang
#
# Qwen4-35B-A3B (Qwen/Qwen4-35B-A3B, Apache-2.0) is a native multimodal MoE:
# 35B total / ~3B active, 1M-token native context, hybrid Gated DeltaNet linear
# attention + Qwen Sparse Attention (QSA), hyper-connections, n-gram embeddings,
# and an in-checkpoint multi-token-prediction (MTP) layer. 40 layers, 3:1 GDN /
# full-attention cadence, 256 routed experts (top-8) + 1 shared expert, expert
# intermediate 512. Architecture details and day-0 recipes: SGLang cookbook
# (docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B).
#
# INSTALL CAVEAT (read first): Qwen4 is not in an SGLang release yet. The
# cookbook's Docker path is `docker pull lmsysorg/sglang:qwen4` — this script
# defaults to that image. The Python/source path (pull-request branch) is left
# to the user; see the cookbook Deployment section.
#
# Checkpoints (separate repos, switch with --checkpoint). Default is bf16 + MTP
# (the vendor DGX Spark verified cell — see the research table below).
#   bf16 (default) Qwen/Qwen4-35B-A3B       ~106 GiB incl. ~38 GiB PLE table.
#                  File-backed PLE offload (--ple-offload-backend file, ~8 GiB
#                  resident-set cap) + mem-fraction 0.70. Verified on the vendor
#                  DGX Spark matrix, but not re-measured in this repo.
#   fp8            Qwen/Qwen4-35B-A3B-FP8  ~56 GiB incl. ~19 GiB PLE table. PLE
#                  stays in unified memory; mem-fraction 0.60 (None/MTP). The
#                  official memory-friendlier alternative — no NVMe dependency,
#                  more KV headroom than BF16. Verified on the vendor DGX Spark
#                  matrix.
#   nvfp4          RadixArk/Qwen4-35B-A3B-NVFP4 (third-party) ~44 GiB incl. ~19
#                  GiB PLE table. --no-ple-offload-embedding (PLE in GPU) +
#                  mem-fraction 0.65. Third-party checkpoint — unverified.
#
# Research verdicts (SGLang cookbook, DGX Spark cells — all marked verified:true):
#   MTP (NEXTN 3/1/4) beats DFlash2 here. DFlash2 needs the Qwen4 DFlash
#   hidden-state capture change that is NOT yet in the published qwen4 image,
#   and the draft runs BF16 KV (the target also falls back to BF16 KV instead
#   of the default FP4 KV). It is documented in the README but NOT wired in
#   here. MTP: in-checkpoint head, no extra draft repo, nothing to patch.
#   Cache settings: radix cache ON (default; only tight 32GB/16GB cells
#   disable it). --context-length is capped at 262144 by default (full 1M is
#   the native claim; it does not fit this box at these mem-fractions).
#   --max-running-requests: SGLang resets it to 48 when MTP is on and the flag
#   is unset (vendor warning) — always passed explicitly (default 16).
#
# Common to all: --trust-remote-code, --qsa-indexer-dtype fp8_e4m3,
# --linear-attn-prefill-backend/--linear-attn-decode-backend flashinfer,
# --mamba-ssm-dtype bfloat16, --reasoning-parser qwen4, --tool-call-parser qwen4,
# --tp 1 (TP>1 is not covered here — the Spark recipe is single-node).
#
# Sampling: the checkpoint ships generation_config.json defaults — leave
# sampling unset in requests and SGLang inherits them. Thinking mode is on by
# default (reasoning_effort=high, preserve_thinking); set
# chat_template_kwargs.reasoning_effort per request ("xhigh"/"high"/"low"/"off").
#
# Memory: weights alone are ~106 GiB (BF16) against a 128 GiB unified box;
# the engine budget at 0.70 (~89.6 GiB) leaves ~38 GiB for OS + services. Change ONE knob per restart and re-check `free -g` —
# unified memory is shared with the OS, and stacking knobs is the documented
# path to an OOM kill.
#
# Usage:
#   ./deploy-qwen4.sh up                        # BF16 + MTP (default; vendor DGX Spark cell)
#   ./deploy-qwen4.sh up --checkpoint fp8       # FP8 + MTP (memory-friendlier alternative)
#   ./deploy-qwen4.sh up --checkpoint nvfp4     # third-party NVFP4 checkpoint
#   ./deploy-qwen4.sh up --speculative none     # no speculative decoding
#   ./deploy-qwen4.sh up --text-only            # disable multimodal serving
#   ./deploy-qwen4.sh up --dry-run              # print the container command
#   ./deploy-qwen4.sh up --wait 120             # readiness wait (default 1800s)
#   ./deploy-qwen4.sh status | logs | verify | down | diag | pool
#
# Env overrides: NAME, SERVED_NAME, PORT, CTX, MEMFRAC, IMAGE, MODEL,
# MAX_RUNNING, SPECULATIVE, CHECKPOINT, WAIT, METRICS, MULTIMODAL
set -euo pipefail

NAME="${NAME:-qwen4}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"
PORT="${PORT:-30000}"
CTX="${CTX:-262144}"
IMAGE="${IMAGE:-lmsysorg/sglang:qwen4}"
CHECKPOINT="${CHECKPOINT:-bf16}"
SPECULATIVE="${SPECULATIVE:-mtp}"
MEMFRAC="${MEMFRAC:-}"
USER_MEMFRAC=0
USER_MODEL=0
MODEL="${MODEL:-}"
if [[ -n "$MEMFRAC" ]]; then USER_MEMFRAC=1; fi
if [[ -n "$MODEL" ]];  then USER_MODEL=1;  fi
MAX_RUNNING="${MAX_RUNNING:-16}"
WAIT="${WAIT:-1800}"
METRICS="${METRICS:-1}"
MULTIMODAL="${MULTIMODAL:-1}"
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
    --dry-run)     DRY_RUN=1 ;;
    --checkpoint)  CHECKPOINT="$2"; shift ;;
    --speculative) SPECULATIVE="$2"; shift ;;
    --ctx)         CTX="$2"; shift ;;
    --memfrac)     MEMFRAC="$2"; USER_MEMFRAC=1; shift ;;
    --port)        PORT="$2"; shift ;;
    --name)        NAME="$2"; shift ;;
    --image)       IMAGE="$2"; shift ;;
    --model)       MODEL="$2"; USER_MODEL=1; shift ;;
    --max-running-requests) MAX_RUNNING="$2"; shift ;;
    --wait)        WAIT="$2"; shift ;;
    --text-only)   MULTIMODAL=0 ;;
    --no-metrics)  METRICS=0 ;;
    -h|--help)     usage; exit 0 ;;
    *) die "unknown flag: $1 (try --help)" ;;
  esac
  shift
done

# ---------- checkpoint presets ----------
checkpoint_default_memfrac() {
  case "$CHECKPOINT" in
    fp8)   printf '%s' "0.60" ;;   # None/MTP per vendor DGX Spark guidance
    bf16)  printf '%s' "0.70" ;;
    nvfp4) printf '%s' "0.65" ;;
  esac
}
checkpoint_default_model() {
  case "$CHECKPOINT" in
    fp8)   printf '%s' "Qwen/Qwen4-35B-A3B-FP8" ;;
    bf16)  printf '%s' "Qwen/Qwen4-35B-A3B" ;;
    nvfp4) printf '%s' "RadixArk/Qwen4-35B-A3B-NVFP4" ;;
  esac
}

case "$CHECKPOINT" in
  fp8|bf16|nvfp4) ;;
  *) die "--checkpoint must be fp8|bf16|nvfp4 (got '$CHECKPOINT')" ;;
esac

case "$SPECULATIVE" in
  none|mtp) ;;
  *) die "--speculative must be none|mtp (got '$SPECULATIVE'); DFlash2 is documented in the README, not wired in" ;;
esac

(( USER_MODEL )) || MODEL="$(checkpoint_default_model)"
(( USER_MEMFRAC )) || MEMFRAC="$(checkpoint_default_memfrac)"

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
    die "port ${PORT} already in use (pick another with --port)"
  fi
}

check_memory() {
  # Engine reserves MEMFRAC of unified memory; the rest must survive the OS +
  # other ambient services (~6-8 GiB). Below ~12 GiB headroom a shared GB10
  # gets OOM-killed and needs a power cycle.
  local total
  total=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}') || total=""
  [[ -z "$total" ]] && return 0
  local headroom
  headroom=$(python3 -c "print(int(${total} * (1 - ${MEMFRAC})))" 2>/dev/null)
  if [[ -n "$headroom" ]] && (( headroom < 12 )); then
    die "mem-fraction ${MEMFRAC} leaves only ${headroom} GiB of ${total} GiB for OS + services — lower --memfrac (default $(checkpoint_default_memfrac))"
  fi
  log "memory: ${total} GiB total, ${headroom} GiB for OS + services (mem-fraction ${MEMFRAC})"
}

check_image_arch() {
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    log "pulling $IMAGE (arm64 manifest required on GB10)"
    docker pull "$IMAGE" >/dev/null
  fi
  local arch
  arch=$(docker image inspect -f '{{.Architecture}}' "$IMAGE" 2>/dev/null || echo unknown)
  if [[ "$arch" != "arm64" && "$arch" != "aarch64" ]]; then
    die "image architecture is '$arch', not arm64 — GB10 is aarch64. Use an arm64 lmsysorg/sglang:qwen4 manifest."
  fi
  log "image arch: $arch"
}

# ---------- command builder ----------
build_run_args() {
  RUN_ARGS=(run -d --name "$NAME" --restart unless-stopped
    --gpus all --network host --ipc host --shm-size 16g
    --ulimit memlock=-1 --ulimit stack=67108864
    -e MAX_JOBS=4
    -e HF_HUB_DISABLE_XET=1
    -v "$CACHE:/root/.cache")
}

build_server_args() {
  SRV_ARGS=(python3 -m sglang.launch_server
    --model-path "$MODEL"
    --served-model-name "$SERVED_NAME"
    --tp 1
    --trust-remote-code
    --qsa-indexer-dtype fp8_e4m3
    --linear-attn-prefill-backend flashinfer
    --linear-attn-decode-backend flashinfer
    --mamba-ssm-dtype bfloat16
    --reasoning-parser qwen4
    --tool-call-parser qwen4
    --host 0.0.0.0
    --port "$PORT"
    --context-length "$CTX"
    --mem-fraction-static "$MEMFRAC"
    --max-running-requests "$MAX_RUNNING")

  case "$CHECKPOINT" in
    bf16)  SRV_ARGS+=(--ple-offload-backend file) ;;
    nvfp4) SRV_ARGS+=(--no-ple-offload-embedding) ;;
    fp8)   : ;;
  esac

  if (( MULTIMODAL )); then
    SRV_ARGS+=(--enable-multimodal)
  else
    SRV_ARGS+=(--disable-multimodal)
  fi
  (( METRICS )) && SRV_ARGS+=(--enable-metrics)

  if [[ "$SPECULATIVE" == "mtp" ]]; then
    SRV_ARGS+=(--speculative-algorithm NEXTN
               --speculative-num-steps 3
               --speculative-eagle-topk 1
               --speculative-num-draft-tokens 4)
  fi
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

  log "starting $NAME (checkpoint=$CHECKPOINT spec=$SPECULATIVE ctx=$CTX memfrac=$MEMFRAC model=$MODEL port=$PORT)"
  docker "${RUN_ARGS[@]}" "$IMAGE" "${SRV_ARGS[@]}" >/dev/null
  log "host networking: no PORTS entry in 'docker ps' is expected; the server binds 0.0.0.0:${PORT} on this host"

  sleep 3
  if ! is_up; then
    dump_logs 60 >&2
    die "container exited immediately — see logs above"
  fi

  if (( WAIT > 0 )); then
    local t0=$SECONDS last_note=0 tail_line
    log "waiting up to ${WAIT}s (cold start downloads weights — ~56 GiB FP8 / ~106 GiB BF16 — then compiles kernels)"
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

  cmd_pool || true
}

cmd_pool() {
  docker logs "$NAME" 2>&1 | grep -aoE 'context_len=[0-9]+|max_total_num_tokens=[0-9]+' | tail -2 || true
  local pool
  pool=$(docker logs "$NAME" 2>&1 | grep -aoE 'max_total_num_tokens=[0-9]+' | tail -1 | cut -d= -f2)
  [[ -z "$pool" ]] && return 0
  echo "KV pool: ${pool} tokens"
  if (( CTX > pool )); then
    log "WARN: --ctx ${CTX} exceeds the KV pool (${pool}); requests longer than ${pool} will be rejected — lower --ctx or raise --memfrac"
  else
    local sessions
    sessions=$(( pool / CTX ))
    echo "single-session context: up to ${pool} tokens (current --ctx ${CTX})"
    echo "sessions at --ctx ${CTX}: ~${sessions} per replica"
  fi
}

cmd_status() {
  docker ps -a --filter "name=^${NAME}$" --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}' || true
  if ready; then
    echo "ready: answering on 127.0.0.1:${PORT}"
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
  curl -sS "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"${SERVED_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France?\"}],\"max_tokens\":16,\"temperature\":0}"
  echo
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
