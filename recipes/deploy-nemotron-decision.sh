#!/usr/bin/env bash
# deploy-nemotron-decision.sh — NVIDIA Nemotron 3.5 Decision 8B on a DGX Spark
# (SGLang decision-model server).
#
# WHAT THIS MODEL IS (and is not)
# -------------------------------
# A *decision* model, not a chat model. You send a state (text/JSON), a
# question, and a list of options (choice / yes_no / score); it returns the
# probability of every option in one bidirectional forward pass — no text is
# generated. Endpoints: /v1/decisions and /v1/systemone (SGLang extensions,
# plain HTTP — not OpenAI SDK methods). Checkpoint limits: 512 questions per
# request, 2-501 options/levels, 131,072 tokens per read. Every answer ships
# a confidence (label_mass) — use it to escalate low-confidence calls to a
# bigger model or a human.
#
# Do NOT point a chat client (or a litellm chat route) at this server: the
# Nemotron checkpoint rejects multi-token generation. It is a classifier /
# router / safety-gate sidecar. (SGLang can also turn *any* chat model into a
# decision model via /v1/decisions — different setup, see the SGLang docs.)
#
# CHECKPOINTS
# -----------
#   bf16  (default) nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16  ~17 GB
#         weights. The SGLang-verified DGX Spark cell: the vendor matrix marks
#         BF16 "verified" on DGX Spark 128GB (and H100/B200/GB300/RTX PRO
#         6000); NVFP4 is NOT in the verified matrix.
#   nvfp4 (opt-in)  nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4  ~6.6 GiB
#         weights (mixed NVFP4/FP8 projections, BF16 activations). Blackwell
#         only — GB10 IS Blackwell and the Marlin-style W4A16 path worked for
#         Qwen4's experts on SM121, but this checkpoint's NVFP4 layout is NOT
#         re-verified on SM121 in this repo. Try it, then gate on `verify`.
#
# IMAGE PIN (important)
# --------------------
# Default: lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d — multi-arch
# (arm64 manifest confirmed on Docker Hub), CUDA 13. Why this exact tag:
#   * The decision stack (serving_decisions.py, entrypoints/systemone/,
#     models/nemotron_decision.py, the Nemotron cookbook) is present at commit
#     2e64d25d — verified against the GitHub tree for that commit.
#   * It is the NEWEST published nightly: lmsysorg's nightly builds stopped at
#     2026-12-15. The other tags are all older or unrelated: `latest`
#     (2026-12-01), `qwen4` (2026-12-04, day-0 Qwen4 build — predates the
#     decision merge), `spark` (2025-11-06).
#   * `verify` is the gate: it POSTs a real /v1/decisions request. An HTTP 404
#     there means the image predates decision support — pull a newer nightly
#     (or build from source) and re-pin via --image / IMAGE.
#
# MEMORY & THE PREFILL CEILING
# ----------------------------
# No --mem-fraction-static by default: automatic sizing keeps the 128K-token
# prefill ceiling on GPUs with >=60 GiB memory (a Spark qualifies). Passing
# --mem-fraction-static SKIPS automatic activation sizing and drops the
# ceiling to 16K unless --max-prefill-tokens raises it — prompts above the
# ceiling fail hard ("requires the complete prompt in one prefill"). The
# checkpoint limit is 131,072 tokens per read either way.
#
# COEXISTENCE WITH QWEN4 (one 128 GB Spark) — arithmetic, not measured:
#   * Standalone (recommended): defaults. ~17 GB weights + pool; a Spark has
#     room to spare.
#   * Beside qwen4 @ 0.75 (~92 GB reserved, ~30 GB free): BF16 does NOT fit
#     comfortably (17 GB weights + pool would push the OS under the 12 GiB
#     floor). Options: (a) run this on the OTHER Spark (luna) — cleanest;
#     (b) NVFP4 sidecar (~7 GB weights; --memfrac ~0.35 of the ~30 GB free
#     leaves the OS ~20 GB); (c) drop qwen4 to 0.65 (~40 GB free) and run
#     BF16 here at --memfrac ~0.45. The headroom formula in check_memory
#     assumes an otherwise-free box; for sidecars compute against the free
#     memory at startup. Co-located runs need distinct --port values
#     (`check_port` refuses collisions).
#
# SMALL FOOTPRINT (--lean)
# ------------------------
# --lean = NVFP4 weights + --mem-fraction-static 0.12 + --max-prefill-tokens
# 16384: on an EMPTY box that is a ~14 GiB engine budget (~105 GiB stays with
# the OS), so the decision model can live permanently beside qwen4 instead of
# needing its own machine. Flags you pass explicitly win over the profile.
# Trade-off: the 16K prefill ceiling rejects reads longer than ~16K tokens
# (gate/triage states are usually <2K; the checkpoint allows 131,072).
# For a SIDECAR beside another engine, mem-fraction is a fraction of memory
# FREE AT STARTUP — 0.12 of ~30 GB free is ~3.6 GiB, too small to load: pass
# --memfrac ~0.4 (or compute 12 GiB / free-at-startup) instead of --lean's
# default.
#
# POST-TRAINING
# -------------
# LoRA adapters are first-class: --lora name=/path/to/adapter (repeatable;
# each becomes a separate value of one --lora-paths, SGLang's nargs="*"
# form), then request "model": "<served-name>:name". NVIDIA's open recipes:
# NeMo AutoModel + the model-distillation-finetuning-recipes repo (a
# Docusign example: F1 66%->82% on document classification, ~3 h on one
# GPU). Validate any adapter on examples from its intended task.
#
# LICENSE: OpenMDW-1.1 (commercial use OK; attribution required — keep the
# checkpoint's attribution/NOTICE with any redistribution).
#
# Usage:
#   ./deploy-nemotron-decision.sh up                     # BF16 (verified cell)
#   ./deploy-nemotron-decision.sh up --checkpoint nvfp4  # ~6.6 GiB (Blackwell; verify first)
#   ./deploy-nemotron-decision.sh up --lean               # small footprint: NVFP4 + 0.12 + 16K prefill (~14 GiB budget, empty box)
#   ./deploy-nemotron-decision.sh up --memfrac 0.35 --max-prefill 16384  # sidecar profile
#   ./deploy-nemotron-decision.sh up --lora task=/opt/adapters/triage
#   ./deploy-nemotron-decision.sh up --dry-run           # print the container command
#   ./deploy-nemotron-decision.sh up --wait 120          # readiness wait (default 900s)
#   ./deploy-nemotron-decision.sh status | logs | verify | down | diag | pool
#
# Env overrides: NAME, SERVED_NAME, PORT, IMAGE, MODEL, CHECKPOINT, MEMFRAC,
# MAX_PREFILL, LORA_PATHS, OOM_SCORE_ADJ, WAIT, METRICS
set -euo pipefail

NAME="${NAME:-nemotron-decision}"
SERVED_NAME="${SERVED_NAME:-nemotron-decision}"
PORT="${PORT:-30000}"
IMAGE="${IMAGE:-lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d}"
CHECKPOINT="${CHECKPOINT:-bf16}"
MODEL="${MODEL:-}"
MEMFRAC="${MEMFRAC:-}"
MAX_PREFILL="${MAX_PREFILL:-}"
LORA_PATHS="${LORA_PATHS:-}"   # env form: space-separated "name=path" values
LORA_ADAPTERS=()
if [[ -n "$LORA_PATHS" ]]; then
  read -ra LORA_ADAPTERS <<< "$LORA_PATHS"
fi
USER_MODEL=0
if [[ -n "$MODEL" ]]; then USER_MODEL=1; fi
USER_CHECKPOINT=0
OOM_SCORE_ADJ="${OOM_SCORE_ADJ:--900}"
WAIT="${WAIT:-900}"
METRICS="${METRICS:-1}"
EXTRA_ENV=()
DRY_RUN=0
LEAN=0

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
    --dry-run)       DRY_RUN=1 ;;
    --lean)          LEAN=1 ;;
    --checkpoint)    CHECKPOINT="$2"; USER_CHECKPOINT=1; shift ;;
    --port)          PORT="$2"; shift ;;
    --name)          NAME="$2"; shift ;;
    --image)         IMAGE="$2"; shift ;;
    --model)         MODEL="$2"; USER_MODEL=1; shift ;;
    --memfrac)       MEMFRAC="$2"; shift ;;
    --max-prefill)   MAX_PREFILL="$2"; shift ;;
    --lora)          LORA_ADAPTERS+=("$2"); shift ;;
    --oom-score-adj) OOM_SCORE_ADJ="$2"; shift ;;
    --env)           EXTRA_ENV+=("$2"); shift ;;
    --wait)          WAIT="$2"; shift ;;
    --no-metrics)    METRICS=0 ;;
    -h|--help)       usage; exit 0 ;;
    *) die "unknown flag: $1 (try --help)" ;;
  esac
  shift
done

# --lean: small-footprint sidecar profile. Applies only to knobs the user did
# not set explicitly (see the SMALL FOOTPRINT header section for the math).
if (( LEAN )); then
  (( USER_CHECKPOINT )) || CHECKPOINT="nvfp4"
  [[ -n "$MEMFRAC" ]]     || MEMFRAC="0.12"
  [[ -n "$MAX_PREFILL" ]] || MAX_PREFILL="16384"
  log "lean profile: checkpoint=$CHECKPOINT mem-fraction=${MEMFRAC} max-prefill=${MAX_PREFILL} (~14 GiB engine budget on an EMPTY box; mem-fraction is a fraction of memory free at STARTUP — for a sidecar beside another engine pass a higher --memfrac)"
  if [[ "$CHECKPOINT" == "bf16" ]] && python3 -c "import sys; sys.exit(0 if float('${MEMFRAC}') < 0.16 else 1)" 2>/dev/null; then
    log "WARN: BF16 weights are ~17 GiB — mem-fraction ${MEMFRAC} may not fit them; consider --memfrac 0.20 with --lean"
  fi
fi

checkpoint_default_model() {
  case "$CHECKPOINT" in
    bf16)  printf '%s' "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16" ;;
    nvfp4) printf '%s' "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4" ;;
  esac
}

case "$CHECKPOINT" in
  bf16|nvfp4) ;;
  *) die "--checkpoint must be bf16|nvfp4 (got '$CHECKPOINT')" ;;
esac

# The prefill-ceiling warning fires wherever MEMFRAC is set — including
# --dry-run, so it is covered by the hermetic smoke suite.
if [[ -n "$MEMFRAC" ]]; then
  log "NOTE: --mem-fraction-static skips SGLang's automatic activation sizing — the prefill ceiling drops to 16K tokens unless --max-prefill raises it (checkpoint limit 131072). Long states may fail with 'requires the complete prompt in one prefill'."
fi

(( USER_MODEL )) || MODEL="$(checkpoint_default_model)"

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
  # Decision-model footprint: weights + one prefill/pool buffer + OS.
  # BF16 weights ~17 GB -> want >= 24 GiB total; NVFP4 ~7 GB -> >= 16 GiB.
  # (Arithmetic from checkpoint sizes, not a measurement on GB10.)
  local total
  total=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}') || total=""
  [[ -z "$total" ]] && return 0
  local need=24
  [[ "$CHECKPOINT" == "nvfp4" ]] && need=16
  if (( total < need )); then
    die "checkpoint ${CHECKPOINT} needs >= ${need} GiB (weights + prefill pool + OS); this box has ${total} GiB — use the smaller checkpoint or a bigger GPU"
  fi
  if [[ -n "$MEMFRAC" ]]; then
    # Formula assumes an otherwise-free box (mem-fraction is a fraction of
    # memory free at startup). For sidecars beside another engine, compute
    # against the free memory at startup — see the coexistence section above.
    local headroom
    headroom=$(python3 -c "print(int(${total} * (1 - ${MEMFRAC})))" 2>/dev/null)
    if [[ -n "$headroom" ]] && (( headroom < 12 )); then
      die "mem-fraction ${MEMFRAC} leaves only ${headroom} GiB of ${total} GiB for OS + services — lower --memfrac (sidecar profiles in the header compute this)"
    fi
    log "memory: ${total} GiB total, mem-fraction ${MEMFRAC} -> ~${headroom} GiB estimated OS + service headroom (formula; verify with free -g under load)"
  else
    log "memory: ${total} GiB total — auto sizing (no --mem-fraction-static): 128K prefill ceiling on >=60 GiB GPUs"
  fi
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
  # Deliberately minimal: this mirrors the SGLang-verified DGX Spark cell
  # (model-path + host + port). No speculative decoding, no multimodal, no
  # parsers, no KV-dtype flags — the checkpoint rejects images and
  # multi-token generation, and prefix cache/chunked prefill are disabled
  # automatically for bidirectional decision reads.
  SRV_ARGS=(python3 -m sglang.launch_server
    --model-path "$MODEL"
    --served-model-name "$SERVED_NAME"
    --tp 1
    --host 0.0.0.0
    --port "$PORT")
  [[ -n "$MEMFRAC" ]]     && SRV_ARGS+=(--mem-fraction-static "$MEMFRAC")
  [[ -n "$MAX_PREFILL" ]] && SRV_ARGS+=(--max-prefill-tokens "$MAX_PREFILL")
  # SGLang's --lora-paths takes nargs="*": one flag, one value per adapter.
  if (( ${#LORA_ADAPTERS[@]} )); then
    SRV_ARGS+=(--lora-paths "${LORA_ADAPTERS[@]}")
  fi
  # LiteLLM cache-read counting: SGLang only populates
  # usage.prompt_tokens_details.cached_tokens with this flag (default off;
  # gated in the serving usage processor). Server-level arg — model-independent
  # (a no-op for bidirectional decision reads, which disable prefix cache).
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

  log "starting $NAME (checkpoint=$CHECKPOINT model=$MODEL port=$PORT memfrac=${MEMFRAC:-auto})"
  if [[ "$CHECKPOINT" == "nvfp4" ]]; then
    log "NOTE: NVFP4 on GB10/SM121 is an opt-in, not re-verified in this repo — gate on '$0 verify' after startup"
  fi
  docker "${RUN_ARGS[@]}" "$IMAGE" "${SRV_ARGS[@]}" >/dev/null
  log "host networking: no PORTS entry in 'docker ps' is expected; the server binds 0.0.0.0:${PORT} on this host"

  sleep 3
  if ! is_up; then
    dump_logs 60 >&2
    die "container exited immediately — see logs above"
  fi

  if (( WAIT > 0 )); then
    local t0=$SECONDS last_note=0 tail_line
    log "waiting up to ${WAIT}s (cold start downloads ~17 GB BF16 / ~7 GB NVFP4 weights, then loads)"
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

  log "decision API: POST /v1/decisions (and /v1/systemone) on :${PORT} — NOT a chat endpoint; run '$0 verify' for the sanity check"
  cmd_pool || true
}

cmd_pool() {
  # Decision models have no chat KV pool (prefix cache is disabled
  # automatically for bidirectional reads). The binding budget is the
  # prefill ceiling for one read: state + questions + options must fit it.
  docker logs "$NAME" 2>&1 | grep -aoE 'max_prefill_tokens=[0-9]+|max_total_num_tokens=[0-9]+' | tail -3 || true
  echo "note: decision model — no chat KV pool; each read (state + up to 512 questions + options) must fit the prefill ceiling (checkpoint limit 131,072 tokens; auto sizing gives 128K on >=60 GiB GPUs, 16K when --mem-fraction-static is set)"
}

cmd_status() {
  docker ps -a --filter "name=^${NAME}$" --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}' || true
  if ready; then
    echo "ready: answering decisions on 127.0.0.1:${PORT}"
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
  printf 'GET /health       -> '; curl -s -m 5 -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:${PORT}/health" || echo "  (no response)"
  printf 'GET /v1/models    -> '; curl -s -m 5 -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:${PORT}/v1/models" || echo "  (no response)"
  # 405 (Method Not Allowed) here means the decisions route EXISTS;
  # 404 means the image predates decision support (see the IMAGE pin note).
  printf 'GET /v1/decisions -> '; curl -s -m 5 -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:${PORT}/v1/decisions" || echo "  (no response)"
  echo
  echo "== last 40 lines =="
  dump_logs 40
}

cmd_logs() { docker logs -f --tail 120 "$NAME"; }

cmd_verify() {
  # Real end-to-end gate: POST a decision request, expect probabilities back.
  # A 404 here means the image predates decision support (see the header).
  local body resp code payload
  body='{"model":"'"${SERVED_NAME}"'","input":{"ticket":"The service is down. All users are affected."},"questions":[{"id":"down","type":"yes_no","question":"Is the service down?"},{"id":"team","type":"choice","question":"Which team should handle this ticket?","options":[{"name":"billing","description":"Payments and invoices"},{"name":"operations","description":"Service outages"}]}]}'
  if ! resp=$(curl -sS -m 120 -w '\n%{http_code}' "http://127.0.0.1:${PORT}/v1/decisions" \
        -H 'Content-Type: application/json' -d "$body"); then
    die "verify: request failed — is the server up on :${PORT}? run '$0 diag'"
  fi
  code="${resp##*$'\n'}"
  payload="${resp%$'\n'*}"
  echo "$payload" | python3 -m json.tool 2>/dev/null || echo "$payload"
  if [[ "$code" != "200" ]]; then
    die "verify: HTTP ${code} — a 404 means this image predates decision support; pull a newer nightly (or build from source) and re-pin via --image / IMAGE"
  fi
  # Sanity: the ticket says the service is down, so P(yes) should be > 0.5.
  if ! echo "$payload" | python3 -c '
import json, sys
d = json.load(sys.stdin)
p = d["answers"]["down"]["probabilities"]["yes"]
print(f"sanity: P(service down) = {p:.3f} -> " + ("PASS" if p > 0.5 else "FAIL (model says the service is NOT down)"))
sys.exit(0 if p > 0.5 else 1)
' 2>/dev/null; then
    log "WARN: sanity check could not run or failed — inspect the response JSON above (shape may differ from the docs)"
  fi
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