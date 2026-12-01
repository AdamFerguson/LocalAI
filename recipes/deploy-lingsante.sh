#!/usr/bin/env bash
# deploy-lingsante.sh — LingSante-3.1-flash (560B MoE, 25B active) on a 2× DGX Spark
# (GB10) setup.
#
# WHY THIS EXISTS AND WHAT IT REFUSES TO CLAIM
# --------------------------------------------
# LingSante-3.1-flash (inclusionAI/LingSante-3.1-flash, 560B total / 25B active,
# 1M context claim — config.json ships 262,144) is a hybrid-linear MoE:
# 63 KDA (linear attention) + 9 Gated MLA layers (7:1), 512 routed experts (8
# active), 1 shared expert, 4 dense layers, 64 heads, hidden 4096, expert
# intermediate 1280, vocab 157,184. The checkpoint's config needs YaRN ×4 to
# reach the 1M claim (rope_scaling factor 4.0, original_max_position_embeddings
# 262144, rope_theta 6000000, partial_rotary_factor 0.5 — the keys are the ones
# in the Ling-3.1-flash SGLang cookbook; vLLM needs all four).
#
# Memory math on this 2× GB10 setup (2 × 128 GiB unified = 256 GiB total):
#   - Vendor MXFP4 (inclusionAI/LingSante-3.1-flash-MXFP4): 292 GiB on disk,
#     ~73 GiB/rank at TP=4 → needs 4 × GB10 (TP4 + EP4). At TP=2 a rank would
#     need ~146 GiB against a 128 GiB box — it cannot load, does not fit.
#   - Official FP8 / BF16 weights (~560–1130 GiB): no fit.
#   - Third-party Q8_0 GGUF (Xylolabs, 608 GiB): no fit.
#   - Third-party SAGE REXL3 1.51 bpw pack (vcruz305): 106.25 GiB resident
#     (115.37 GB on disk, 24 shards), sized for a single 128 GiB-class spark.
#     This is the only documented path that fits this hardware, on ONE spark.
#   - Third-party EXL3 4.05 bpw pack (isola-tropicale): ~4.05 bpw on 560B is
#     ~285 GiB on disk — no fit.
#
# Honest conclusion: LingSante-3.1-flash at any trustworthy precision does
# NOT fit 2 × GB10. A 2-spark setup can serve the same medical lineage with
# Ling-3.0-flash-Sante (124B / 5.1B active, ~quarter of the size) — the
# recommended alternative on 2 Sparks. This recipe serves the one viable
# profile honestly: the vcruz305 SAGE REXL3 1.51 bpw pack on one Spark, with
# the second Spark left idle. Do NOT run the vendor MXFP4 through this script
# expecting it to fit — it refuses.
#
# Quality caveats for the REXL3 pack (vcruz305, method not published):
#   - 88.68% top-1 agreement vs the unquantized checkpoint (float64, full vocab,
#     15,680 teacher-forced predictions), mean KLD 0.1662.
#   - 1.51 bpw is extremely aggressive. Medical outputs from this pack must be
#     verified by qualified humans; this is a research-grade serving path.
#
# The engine behind the REXL3 pack is third-party and NOT re-measured in this
# repo. The documented serving path for the class of GB10 EXL3-style pack is
# the exllamav3 engine behind TabbyAPI (the official ExLlamaV3 backend server;
# see the DeepSeek V4 Flash on a DGX Spark recipe and tabbyAPI's wiki).
# Because the pack's exact server invocation is not something this repo can
# verify, the script takes the exact engine command as an env override (see
# --serve-cmd / SERVE_CMD below) and refuses to invent one. The repo's own
# inkling recipe shows the fully-measured reference path for a smaller model.
#
# Usage:
#   ./deploy-lingsante.sh up                  # REXL3 single-Spark profile (default)
#   ./deploy-lingsante.sh up --dry-run        # print the docker command only
#   ./deploy-lingsante.sh up --wait 600       # wait for readiness (default 1800s)
#   ./deploy-lingsante.sh status | logs | verify | down | diag | pool
#   ./deploy-lingsante.sh up --profile mxfp4-tp4   # refused on 2 nodes (see above)
#
# Env overrides: PORT, CTX, BUDGET, PACK, NAME, IMAGE, SERVE_CMD, WAIT, SERVED_NAME
set -euo pipefail

NAME="${NAME:-lingsante}"
SERVED_NAME="${SERVED_NAME:-LingSante-3.1-flash}"
PORT="${PORT:-30000}"
CTX="${CTX:-262144}"
BUDGET="${BUDGET:-118}"          # GiB of unified memory the stack may use (weights + headroom)
PACK="${PACK:-$HOME/.cache/lingsante-rexl3}"
IMAGE="${IMAGE:-ghcr.io/theroyallab/tabbyapi:latest}"
# Exact engine invocation for the REXL3 pack. Honest default: empty — the
# script refuses to invent a server command. Point it at your exllamav3/TabbyAPI
# invocation (see header comment); --dry-run works regardless.
SERVE_CMD="${SERVE_CMD:-}"
WAIT="${WAIT:-1800}"
PROFILE="${PROFILE:-rexl3}"
DRY_RUN=0

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
usage() { awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$0"; }

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then usage; exit 0; fi
CMD="${1:-up}"
[[ $# -gt 0 ]] && shift || true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)     DRY_RUN=1 ;;
    --profile)     PROFILE="$2"; shift ;;
    --port)        PORT="$2"; shift ;;
    --ctx)         CTX="$2"; shift ;;
    --budget)      BUDGET="$2"; shift ;;
    --pack)        PACK="$2"; shift ;;
    --name)        NAME="$2"; shift ;;
    --image)       IMAGE="$2"; shift ;;
    --serve-cmd)   SERVE_CMD="$2"; shift ;;
    --wait)        WAIT="$2"; shift ;;
    -h|--help)     usage; exit 0 ;;
    *) die "unknown flag: $1 (try --help)" ;;
  esac
  shift
done

die_profile() {
  cat >&2 <<'ERR'
error: --profile mxfp4-tp4 is not serviceable on this 2× GB10 (128 GiB ×2) setup.

  Vendor MXFP4 (inclusionAI/LingSante-3.1-flash-MXFP4) is ~292 GiB on disk:
  ~73 GiB per rank at TP=4. At TP=2 it needs ~146 GiB per rank against a
  128 GiB unified box — it cannot load. The documented-good path for this
  model is vLLM TP=4 + EP=4 on 4× GB10 (a 1M-context ring; see the
  DoctorMasterNewb/LingSante-3.1-flash_DGX_Spark_TP4 recipe), which is not
  available here.

  What this repo serves on 2 Sparks: the vcruz305 SAGE REXL3 1.51 bpw pack
  (~106 GiB resident) on ONE Spark. Run:

    ./deploy-lingsante.sh up            # single-Spark REXL3 profile

  See the header comment of this script for the memory math and the quality
  caveats. If you grow to 4 Sparks, revisit the vendor path.
ERR
  exit 1
}

# ---------- preflight ----------
have_docker() { command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; }

is_up()    { docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$NAME"; }
ready()    {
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
  # Weights ~106.25 GiB resident (includes MTP layer) + ~6 GiB OS + headroom.
  # Budget is total GiB the stack may use; refuse below ~112 GiB.
  local total avail
  total=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}') || total=""
  avail=$(free -g 2>/dev/null | awk '/^Mem:/{print $7}') || avail=""
  [[ -z "$total" ]] && return 0
  if [[ "$total" -lt 112 ]]; then
    die "this box has only ${total} GiB unified memory — the REXL3 pack needs >= ~112 GiB (weights ~106 GiB + OS headroom)"
  fi
  log "memory: ${total} GiB total, ${avail} GiB free (budget ${BUDGET} GiB)"
}

check_image_arch() {
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    log "pulling $IMAGE (arm64 manifest required on GB10)"
    docker pull "$IMAGE" >/dev/null
  fi
  local arch
  arch=$(docker image inspect -f '{{.Architecture}}' "$IMAGE" 2>/dev/null || echo unknown)
  if [[ "$arch" != "arm64" && "$arch" != "aarch64" ]]; then
    die "image architecture is '$arch', not arm64 — GB10 is aarch64"
  fi
  log "image arch: $arch"
}

ensure_pack() {
  local idx="$PACK/model.safetensors.index.json"
  if [[ -f "$idx" ]]; then
    local shards
    shards=$(grep -oE '"model-[0-9]{5}-of-[0-9]{5}\.safetensors"' "$idx" | sort -u | wc -l | tr -d ' ')
    log "pack present: $PACK (${shards} shards)"
    return 0
  fi
  die "pack not found at $PACK — download the vcruz305 SAGE REXL3 1.51 bpw pack (24 shards, ~115 GB) yourself:
  hf download vcruz305/LingSante-3.1-Flash-REXL3-SAGE-1.51bpw --local-dir $PACK
  (pack is third-party and unverified in this repo; the method is unpublished)"
}

# ---------- command builders ----------
build_run_args() {
  RUN_ARGS=(run -d --name "$NAME" --restart unless-stopped
    --gpus all --network host --ipc host --shm-size 16g
    --ulimit memlock=-1 --ulimit stack=67108864
    -e MAX_JOBS=4
    -e HF_HUB_DISABLE_XET=1
    -v "$PACK:/model:ro")
}

# ---------- subcommands ----------
cmd_up() {
  case "$PROFILE" in
    rexl3) : ;;
    mxfp4-tp4|mxfp4-tp2|vendor-mxfp4) die_profile ;;
    *) die "unknown profile: $PROFILE (use rexl3)" ;;
  esac

  build_run_args
  local have_serve=1
  if [[ -z "$SERVE_CMD" ]]; then
    have_serve=0
    SERVE="<SERVE_CMD not set>"
  else
    SERVE="$SERVE_CMD"
  fi

  if (( DRY_RUN )); then
    echo "docker $(printf '%q ' "${RUN_ARGS[@]}") $IMAGE bash -c '$SERVE'"
    return 0
  fi

  (( have_serve )) || die "no engine command: set SERVE_CMD (or --serve-cmd) to the exact exllamav3/TabbyAPI invocation for the REXL3 pack (see the script's header). This repo does not invent one and cannot verify it."
  ensure_pack
  have_docker || die "docker daemon not reachable (on a Spark try: sudo docker ...)"
  check_port
  check_memory
  check_image_arch

  if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    log "removing existing container $NAME"
    docker rm -f "$NAME" >/dev/null
  fi

  log "starting $NAME (profile=$PROFILE ctx=$CTX budget=${BUDGET}GiB port=${PORT} serve=$SERVE)"
  docker "${RUN_ARGS[@]}" "$IMAGE" bash -c "$SERVE" >/dev/null
  log "host networking: no PORTS entry in 'docker ps' is expected; the server binds 0.0.0.0:${PORT} on this host"

  sleep 3
  if ! is_up; then
    dump_logs 60 >&2
    die "container exited immediately — see logs above"
  fi

  if (( WAIT > 0 )); then
    local t0=$SECONDS last_note=0 tail_line
    log "waiting up to ${WAIT}s (cold start can take a while)"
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
  docker logs "$NAME" 2>&1 | grep -aoE 'context_len=[0-9]+|max_total_num_tokens=[0-9]+|max_sequence_length=[0-9]+' | tail -2 || true
  echo "REXL3 profile: CTX=${CTX} GiB budget=${BUDGET} — single-Spark serve; the KV pool is engine-reported, not this repo's"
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
  cmd_pool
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
