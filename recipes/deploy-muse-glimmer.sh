#!/usr/bin/env bash
# deploy-muse-glimmer.sh — Meta Muse Glimmer 1.5 (30B multimodal agentic) on a DGX Spark (GB10) with SGLang
#
# WHAT THIS MODEL IS
# ------------------
# Muse Glimmer 1.5 (meta-models/*, Apache-2.0, released 2026-12-17/18) is Meta's
# 30B dense multimodal reasoning model for agentic and coding work: ~28B
# decoder + 1.8B ViT-G/14 perception encoder (52 layers), hybrid attention —
# 39 sliding-window layers (window 2048) + 13 global attention layers (NoPE) —
# GQA 32Q/2KV, 1M+ token context, text+image+video input (no audio).
# Reasoning is always on; depth is set per request via
# chat_template_kwargs.reasoning_effort (low|medium|high|xhigh, default xhigh —
# use high/xhigh for agentic work). Recommended sampling: temperature 1.0,
# top_p 0.95, top_k 64.
#
# ENGINE: SGLang ONLY
# -------------------
# Native Muse Glimmer 1.5 support merged 2026-12-19 (sglang#59492, merge
# fe4a794aaf70, branch muse-glimmer-1.5 — NOT in a release yet; main's model
# code predates it). muse-inference (Meta's own runtime) is rejected for this
# recipe: its CUDA path is x86-64-only (GB10 is aarch64) and it is single-user
# by design — wrong fit for long-running concurrent agent sessions.
#
# IMAGE PIN (important)
# --------------------
# Default: lmsysorg/sglang:dev-muse-glimmer-15 — the cookbook's verified
# image, built from branch commit 871b8b40 (arm64 manifest confirmed on Docker
# Hub; tag list re-checked 2026-12-19 via the Docker Hub API). The final PR
# merge (fe4a794aaf70) landed ~11 h AFTER this image was pushed, so the image
# may lag the merge by a few commits: if `verify` fails, rebuild from source
# at the merge commit (cookbook Python path: git fetch origin
# pull/59492/head:muse-glimmer-1.5) and re-pin via --image / IMAGE. `verify`
# is the gate that Muse 1.5 support is included. Do NOT use the `qwen4` tag
# (predates Muse support); `latest`/nightly tags are built from main, which
# does NOT carry the 1.5 model code yet.
#
# CHECKPOINTS (switch with --checkpoint)
#   nvfp4 (default) meta-models/Muse-Glimmer-1.5-30B-NVFP4 (~17.4 GB QAD,
#          NVFP4 tensor-core weights, Blackwell) + DFlash-2 drafter
#          meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant (~1.9 GB,
#          modelopt_fp4). The vendor's ModelOpt repo — ready to serve, no
#          conversion.
#   bf16           meta-models/Muse-Glimmer-1.5-30B (~59.6 GB) + assistant
#          (~5.5 GB). Full-precision reference; the cookbook's image/video
#          checks ran on BF16 (see MULTIMODAL below).
#   GGUF (llama.cpp) and packed-INT4 are out of scope — refused below; see the
#   checkpoint's GETTING_STARTED.md.
#
# DRAFTER / KV / STABILITY DEFAULTS
#   DFlash-2 drafter ON by default (--no-drafter disables): DFLASH +
#   --speculative-draft-model-path + --speculative-draft-model-quantization
#   modelopt_fp4 (nvfp4 only) + --speculative-draft-kv-cache-dtype bf16 (the
#   draft ALWAYS keeps BF16 KV) + --speculative-num-draft-tokens 16. Exact
#   flags per the merged PR, the checkpoint's GETTING_STARTED.md, and the
#   cookbook's verified DGX Spark cells.
#   KV cache: --kv-cache-dtype bf16 (default; every verified Spark cell).
#   --kv-dtype nvfp4 is an OPT-IN experiment with a loud warning: needs
#   Blackwell + flashinfer-cubin, the cookbook offers it B200-only, and the
#   Qwen4 NVFP4-KV crash/fallback precedent on SM121 (sglang #36806) means
#   verify-before-trust on GB10.
#   --context-length 262144 (256K). KV math: ~13 KB/token across the 13
#   global attention layers (13 x 2 (K+V) x 2 KV heads x 128 dim x 2 bytes)
#   + ~82 MB/seq SWA window (39 layers x 2048 window) => ~3.4 GB KV per 256K
#   session, ~13+ GB for a 1M-token session. The model supports 1M+;
#   --ctx 1048576 is a quiet-box experiment.
#   --max-total-tokens 1048576 (pass "" to unpin): the pool pin is a CEILING
#   — mem-fraction is a fraction of memory FREE AT STARTUP, so the real cap
#   is the engine budget; the engine reports the true pool at startup.
#   --max-running-requests 16, --oom-score-adj -900 (host OOM killer targets
#   other containers first; sglang dies last).
#   --mem-fraction-static 0.80: DEDICATED-NODE assumption. The
#   vendor-verified Spark cells are far more conservative (0.38-0.40 NVFP4,
#   0.65-0.75 BF16) — use those for co-location or shared boxes. The script
#   refuses < 12 GiB headroom and notes the assumption whenever you override
#   memfrac.
#   The cookbook caps DFlash-2 on Spark at --context-length 65536 "to leave
#   room for CUDA graph capture" (BF16 cell) — if startup dies during graph
#   capture at 256K, drop --ctx to 65536 first.
#
# MULTIMODAL
#   The vision tower loads by default (no --language-model-only); --text-only
#   turns it off (frees memory for the KV cache; SGLang then rejects image
#   and video requests). HONEST CAVEAT: the cookbook's verified matrix covers
#   NVFP4 TEXT-ONLY; the image/video checks passed on the BF16 checkpoint
#   (incl. DGX Spark). If `verify`'s image round-trip fails on NVFP4, retry
#   with --checkpoint bf16.
#
# TOPOLOGY: REPLICAS, NOT TP
#   Two Sparks = two independent containers (this recipe, distinct --port
#   values) behind sol's LiteLLM gateway. Do NOT TP=2: at ~19.3 GB of weights
#   (17.4 target + 1.9 draft) the model fits one Spark with room to spare —
#   TP2 adds cross-device sync overhead for zero capacity gain.
#
# CO-LOCATION MATH (128 GB unified memory, shared with the OS)
#   Dedicated node: 0.80 -> ~102 GiB engine budget (~19.3 GiB weights + KV
#   pool + graphs), ~25 GiB left for the OS. Beside qwen4 @ 0.75 (~92 GiB
#   reserved): ~30 GB free at startup — even 0.4 of that (~12 GiB) cannot
#   hold 19.3 GiB of weights + pool. Cleanest: one model per Spark.
#
# HONEST CAVEATS
#   * No GB10 measurements exist yet for this stack — every number here is
#     vendor-verified (SGLang cookbook, image 871b8b40) or arithmetic, none
#     re-measured in this repo. Gate on `verify` before trusting it.
#   * PR-era flags may shift: the merge postdates the pinned image; rebuild
#     from source at fe4a794aaf70 if verify fails.
#   * NVFP4 KV is unproven on SM121 for this model (opt-in, loud warning).
#   * Change ONE knob per restart — unified memory is shared with the OS, and
#     stacking knobs is the documented path to an OOM kill.
#
# Usage:
#   ./deploy-muse-glimmer.sh up                     # NVFP4 + DFlash-2 (verified Spark cell)
#   ./deploy-muse-glimmer.sh up --checkpoint bf16   # BF16 + BF16 assistant (image/video verified)
#   ./deploy-muse-glimmer.sh up --no-drafter        # Standard decoding only
#   ./deploy-muse-glimmer.sh up --text-only         # skip the vision tower
#   ./deploy-muse-glimmer.sh up --kv-dtype nvfp4    # 4-bit KV — opt-in experiment (see header)
#   ./deploy-muse-glimmer.sh up --ctx 65536         # graph-capture headroom (cookbook guidance)
#   ./deploy-muse-glimmer.sh up --env SGLANG_FOO=1  # extra container env (repeatable)
#   ./deploy-muse-glimmer.sh up --dry-run           # print the container command
#   ./deploy-muse-glimmer.sh up --wait 120          # readiness wait (default 1800s)
#   ./deploy-muse-glimmer.sh status | logs | verify | down | diag | pool
#
# Env overrides: NAME, SERVED_NAME, PORT, CTX, MEMFRAC, IMAGE, MODEL, KV_DTYPE,
# MAX_RUNNING, MAX_TOTAL_TOKENS, OOM_SCORE_ADJ, DRAFTER, CHECKPOINT, WAIT,
# METRICS, MULTIMODAL
set -euo pipefail

NAME="${NAME:-muse-glimmer}"
SERVED_NAME="${SERVED_NAME:-muse-glimmer-1.5}"
PORT="${PORT:-30000}"
IMAGE="${IMAGE:-lmsysorg/sglang:dev-muse-glimmer-15}"
CHECKPOINT="${CHECKPOINT:-nvfp4}"
MODEL="${MODEL:-}"
MEMFRAC="${MEMFRAC:-}"
USER_MEMFRAC=0
USER_MODEL=0
CTX="${CTX:-262144}"
KV_DTYPE="${KV_DTYPE:-bf16}"   # bf16 default; nvfp4 is a loud opt-in experiment
MAX_RUNNING="${MAX_RUNNING:-16}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS-1048576}"   # explicit empty disables the pin
OOM_SCORE_ADJ="${OOM_SCORE_ADJ:--900}"
DRAFTER="${DRAFTER:-1}"        # --no-drafter / DRAFTER=0 -> Standard decoding
WAIT="${WAIT:-1800}"
METRICS="${METRICS:-1}"
MULTIMODAL="${MULTIMODAL:-1}"
EXTRA_ENV=()
DRY_RUN=0

if [[ -n "$MEMFRAC" ]]; then USER_MEMFRAC=1; fi
if [[ -n "$MODEL" ]];  then USER_MODEL=1;  fi
(( USER_MEMFRAC )) || MEMFRAC="0.80"   # dedicated-node assumption (see header)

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
    --no-drafter)  DRAFTER=0 ;;
    --ctx)         CTX="$2"; shift ;;
    --memfrac)     MEMFRAC="$2"; USER_MEMFRAC=1; shift ;;
    --port)        PORT="$2"; shift ;;
    --name)        NAME="$2"; shift ;;
    --image)       IMAGE="$2"; shift ;;
    --model)       MODEL="$2"; USER_MODEL=1; shift ;;
    --max-running-requests) MAX_RUNNING="$2"; shift ;;
    --max-total-tokens) MAX_TOTAL_TOKENS="$2"; shift ;;
    --oom-score-adj) OOM_SCORE_ADJ="$2"; shift ;;
    --kv-dtype)    KV_DTYPE="$2"; shift ;;
    --env)         EXTRA_ENV+=("$2"); shift ;;
    --wait)        WAIT="$2"; shift ;;
    --text-only)   MULTIMODAL=0 ;;
    --no-metrics)  METRICS=0 ;;
    -h|--help)     usage; exit 0 ;;
    *) die "unknown flag: $1 (try --help)" ;;
  esac
  shift
done

# ---------- checkpoint presets ----------
checkpoint_default_model() {
  case "$CHECKPOINT" in
    nvfp4) printf '%s' "meta-models/Muse-Glimmer-1.5-30B-NVFP4" ;;
    bf16)  printf '%s' "meta-models/Muse-Glimmer-1.5-30B" ;;
  esac
}
checkpoint_default_drafter() {
  case "$CHECKPOINT" in
    nvfp4) printf '%s' "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant" ;;
    bf16)  printf '%s' "meta-models/Muse-Glimmer-1.5-30B-assistant" ;;
  esac
}

case "$CHECKPOINT" in
  nvfp4|bf16) ;;
  gguf) die "--checkpoint gguf is out of scope for this recipe — GGUF is the llama.cpp path (see the checkpoint's GETTING_STARTED.md); SGLang serves NVFP4 or BF16 here" ;;
  int4) die "--checkpoint int4 (packed INT4) is an engine-author source format, not served by SGLang — use nvfp4 or bf16" ;;
  *) die "--checkpoint must be nvfp4|bf16 (got '$CHECKPOINT')" ;;
esac

case "$KV_DTYPE" in
  bf16|auto) ;;
  nvfp4)
    # Loud opt-in warning — fires wherever the flag is set, including
    # --dry-run, so the hermetic smoke suite covers it.
    log "WARN: --kv-dtype nvfp4 is an opt-in experiment on GB10/SM121: needs Blackwell + flashinfer-cubin, the SGLang cookbook offers it B200-only, and the Qwen4 NVFP4-KV crash/fallback precedent on SM121 (sglang #36806) means verify-before-trust. The DFlash-2 draft keeps BF16 KV regardless."
    ;;
  *) die "--kv-dtype must be bf16|auto|nvfp4 (got '$KV_DTYPE')" ;;
esac

case "$DRAFTER" in
  0|1) ;;
  *) die "DRAFTER must be 0|1 (got '$DRAFTER')" ;;
esac

# The dedicated-node assumption fires wherever MEMFRAC was set explicitly —
# including --dry-run, so the hermetic smoke suite covers it.
if (( USER_MEMFRAC )); then
  log "NOTE: mem-fraction is a fraction of memory FREE AT STARTUP. The 0.80 default assumes a DEDICATED node; the vendor-verified Spark cells are 0.38-0.40 (NVFP4) / 0.65-0.75 (BF16). For co-location compute against the free memory at startup; the cookbook caps DFlash-2 on Spark at ctx 65536 for graph-capture headroom."
fi

(( USER_MODEL )) || MODEL="$(checkpoint_default_model)"
DRAFT="$(checkpoint_default_drafter)"
DRAFT_QUANT=""
[[ "$CHECKPOINT" == "nvfp4" ]] && DRAFT_QUANT="modelopt_fp4"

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
  # Engine reserves MEMFRAC of unified memory; the rest must survive the OS +
  # ambient services. Below ~12 GiB headroom a shared GB10 gets OOM-killed.
  # Formula is OPTIMISTIC — the engine grows under load; check `free -g`.
  local total
  total=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}') || total=""
  [[ -z "$total" ]] && return 0
  local headroom
  headroom=$(python3 -c "print(int(${total} * (1 - ${MEMFRAC})))" 2>/dev/null)
  if [[ -n "$headroom" ]] && (( headroom < 12 )); then
    die "mem-fraction ${MEMFRAC} leaves only ${headroom} GiB of ${total} GiB for OS + services — lower --memfrac (default 0.80 assumes a dedicated node; vendor-verified Spark cells: 0.38-0.40 NVFP4, 0.65-0.75 BF16)"
  fi
  log "memory: ${total} GiB total, ${headroom} GiB estimated OS + service headroom (formula; verify with free -g under load) (mem-fraction ${MEMFRAC})"
}

check_image_arch() {
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    log "pulling $IMAGE (arm64 manifest required on GB10)"
    docker pull "$IMAGE" >/dev/null
  fi
  local arch
  arch=$(docker image inspect -f '{{.Architecture}}' "$IMAGE" 2>/dev/null || echo unknown)
  if [[ "$arch" != "arm64" && "$arch" != "aarch64" ]]; then
    die "image architecture is '$arch', not arm64 — GB10 is aarch64. Use the arm64 lmsysorg/sglang:dev-muse-glimmer-15 manifest (confirmed on Docker Hub), or build from source."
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
  # Mirrors the cookbook's verified DGX Spark cells (nvfp4+dflash: parsers
  # muse/muse, DFLASH + NVFP4 assistant + modelopt_fp4 + BF16 draft KV + 16
  # draft tokens, KV bf16) plus this repo's stability pins (ctx, pool cap,
  # slot cap, oom adj). TP=1: replicas, not TP (see header).
  SRV_ARGS=(python3 -m sglang.launch_server
    --model-path "$MODEL"
    --served-model-name "$SERVED_NAME"
    --tp 1
    --reasoning-parser muse
    --tool-call-parser muse
    --host 0.0.0.0
    --port "$PORT"
    --context-length "$CTX"
    --mem-fraction-static "$MEMFRAC"
    --max-running-requests "$MAX_RUNNING"
    --kv-cache-dtype "$KV_DTYPE")
  [[ -n "$MAX_TOTAL_TOKENS" ]] && SRV_ARGS+=(--max-total-tokens "$MAX_TOTAL_TOKENS")

  if (( DRAFTER )); then
    SRV_ARGS+=(--speculative-algorithm DFLASH
               --speculative-draft-model-path "$DRAFT")
    [[ -n "$DRAFT_QUANT" ]] && SRV_ARGS+=(--speculative-draft-model-quantization "$DRAFT_QUANT")
    SRV_ARGS+=(--speculative-draft-kv-cache-dtype bf16
               --speculative-num-draft-tokens 16)
  fi

  # Vision tower on by default; --text-only adds --language-model-only (the
  # cookbook's flag — SGLang then rejects image/video requests).
  (( MULTIMODAL )) || SRV_ARGS+=(--language-model-only)
  # LiteLLM cache-read counting: SGLang only populates
  # usage.prompt_tokens_details.cached_tokens with this flag (default off;
  # gated in the serving usage processor). Server-level arg — model-independent.
  SRV_ARGS+=(--enable-cache-report)
  (( METRICS )) && SRV_ARGS+=(--enable-metrics)
  # Explicit: the (( METRICS )) line above is the function's last command and
  # returns 1 when metrics are off — set -e would kill the caller mid-up.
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

  local spec="off"
  (( DRAFTER )) && spec="dflash2"
  log "starting $NAME (checkpoint=$CHECKPOINT spec=$spec ctx=$CTX memfrac=$MEMFRAC model=$MODEL port=$PORT)"

  docker "${RUN_ARGS[@]}" "$IMAGE" "${SRV_ARGS[@]}" >/dev/null
  log "host networking: no PORTS entry in 'docker ps' is expected; the server binds 0.0.0.0:${PORT} on this host"

  sleep 3
  if ! is_up; then
    dump_logs 60 >&2
    die "container exited immediately — see logs above (a --reasoning-parser/--tool-call-parser or DFLASH flag rejection here means the image predates Muse 1.5 support — see the IMAGE PIN note)"
  fi

  if (( WAIT > 0 )); then
    local t0=$SECONDS last_note=0 tail_line
    log "waiting up to ${WAIT}s (cold start downloads ~17.4 GB NVFP4 + ~1.9 GB drafter (or ~59.6 + ~5.5 GB BF16), then compiles kernels)"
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
  # Four-stage gate (nemotron-decision pattern): health, completion with
  # reasoning_effort, one tool-call round-trip, one small image (multimodal).
  # A 4xx/5xx on stage 2 usually means the image predates Muse 1.5 support —
  # re-pin --image or build from source at the merge commit (see header).
  local resp code payload

  # -- 1/4 health --
  printf '1/4 GET /health           -> '
  code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/health" || echo "000")
  if [[ "$code" != "200" ]]; then
    echo "$code"
    die "verify: /health returned ${code} — is the server up on :${PORT}? run '$0 diag'"
  fi
  echo "200"

  # -- 2/4 completion + reasoning_effort --
  printf '2/4 chat + reasoning      -> '
  resp=$(curl -sS -m 180 -w '\n%{http_code}' "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"${SERVED_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 15% of 240?\"}],\"max_tokens\":256,\"temperature\":0,\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}}") \
    || die "verify: chat request failed — is the server up on :${PORT}? run '$0 diag'"
  code="${resp##*$'\n'}"
  payload="${resp%$'\n'*}"
  echo "HTTP ${code}"
  if [[ "$code" != "200" ]]; then
    echo "$payload" | head -c 600; echo
    die "verify: chat completion failed — a model/argument error here usually means the image predates Muse 1.5 support; re-pin --image (see the IMAGE PIN note) or build from source at the merge commit"
  fi
  echo "$payload" | python3 -c '
import json, sys
d = json.load(sys.stdin)
m = d["choices"][0]["message"]
c = (m.get("content") or "").strip()
r = m.get("reasoning_content")
print("      answer: " + ((c[:120] + ("..." if len(c) > 120 else "")) if c else "(empty)"))
print("      reasoning_content: " + ("present" if r else "MISSING (the muse reasoning parser may not be wired in this image)"))
sys.exit(0 if c else 1)
' || die "verify: empty completion — inspect the response JSON above"

  # -- 3/4 tool-call round-trip --
  printf '3/4 tool-call round-trip  -> '
  resp=$(curl -sS -m 180 -w '\n%{http_code}' "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"${SERVED_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"Use the get_weather tool to check the weather in Paris. Reply only with the tool call.\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get current weather for a city\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\",\"description\":\"City name\"}},\"required\":[\"city\"]}}}],\"tool_choice\":\"auto\",\"max_tokens\":256,\"temperature\":0}") \
    || die "verify: tool-call request failed — run '$0 diag'"
  code="${resp##*$'\n'}"
  payload="${resp%$'\n'*}"
  echo "HTTP ${code}"
  if [[ "$code" != "200" ]]; then
    echo "$payload" | head -c 600; echo
    die "verify: tool-call request failed with HTTP ${code}"
  fi
  if ! echo "$payload" | python3 -c '
import json, sys
d = json.load(sys.stdin)
m = d["choices"][0]["message"]
tc = m.get("tool_calls") or []
if tc:
    fn = tc[0].get("function", {})
    print("PASS: tool_calls -> " + fn.get("name", "?") + "(" + (fn.get("arguments") or "")[:80] + ")")
    sys.exit(0)
print("FAIL: no tool_calls in the response — the model replied instead of calling the tool")
print("      content: " + ((m.get("content") or "")[:200]))
sys.exit(1)
' 2>/dev/null; then
    die "verify: no structured tool call — if the model simply declined to call the tool, re-run; a persistent absence suggests the image predates the muse tool-call parser"
  fi

  # -- 4/4 image round-trip (multimodal) --
  if (( MULTIMODAL )); then
    printf '4/4 image round-trip      -> '
    local b64 body
    # A 16x16 solid-red PNG, generated with stdlib only (no PIL, no network).
    b64=$(python3 - <<'PY'
import zlib, struct, base64
w = h = 16
px = b'\xe0\x20\x20'
raw = b''.join(b'\x00' + px * w for _ in range(h))
def chunk(t, d):
    c = t + d
    return struct.pack('>I', len(d)) + c + struct.pack('>I', zlib.crc32(c))
png = (b'\x89PNG\r\n\x1a\n'
       + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
       + chunk(b'IDAT', zlib.compress(raw))
       + chunk(b'IEND', b''))
print(base64.b64encode(png).decode())
PY
)
    body=$(MODEL_NAME="$SERVED_NAME" IMG_B64="$b64" python3 - <<'PY'
import json, os
print(json.dumps({
    "model": os.environ["MODEL_NAME"],
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What color is this image? Answer with one word."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + os.environ["IMG_B64"]}}
    ]}],
    "max_tokens": 64,
    "temperature": 0
}))
PY
)
    resp=$(curl -sS -m 120 -w '\n%{http_code}' "http://127.0.0.1:${PORT}/v1/chat/completions" \
      -H 'Content-Type: application/json' -d "$body") \
      || die "verify: image request failed — run '$0 diag'"
    code="${resp##*$'\n'}"
    payload="${resp%$'\n'*}"
    echo "HTTP ${code}"
    if [[ "$code" != "200" ]]; then
      echo "$payload" | head -c 600; echo
      die "verify: image round-trip failed — HONEST CAVEAT: the cookbook's verified matrix covers NVFP4 TEXT-ONLY (image/video checks passed on the BF16 checkpoint). Retry with --checkpoint bf16, or run --text-only if you do not need vision."
    fi
    if ! echo "$payload" | python3 -c '
import json, sys
d = json.load(sys.stdin)
c = ((d["choices"][0]["message"].get("content") or "")).lower()
print("PASS: " + c[:80])
sys.exit(0 if "red" in c else 2)
' 2>/dev/null; then
      log "WARN: the model did not clearly say 'red' for the 16x16 red test image — inspect the response above; a vision-tower/processor mismatch is possible on this image"
    fi
  else
    echo "4/4 image round-trip      -> SKIPPED (--text-only)"
  fi

  echo "verify: PASS — health, reasoning, tool-calling$( (( MULTIMODAL )) && echo ', multimodal' ) all answered on :${PORT}"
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
