#!/usr/bin/env bash
# deploy-inkling.sh — serve Thinking Machines' Inkling 2 Mini on DGX Spark (GB10)
#
# Topology: one TP1/EP1 replica per Spark (default). TP2/EP2 across a 200G link
# is supported but unverified by the vendor for this model — see --role.
#
# Defaults follow the measured-tuned community recipe (thefullctx, 2026-11-21),
# which beats the vendor cookbook cell on DGX Spark:
#   --page-size 16              +19.4% 15.6K-context decode (39.99 -> 47.75 tok/s),
#                               -23% warm prefix TTFT, fastest cold prefill (4.47s)
#   SGLANG_FLASHINFER_MOE_FUSED_FINALIZE + SGLANG_OPT_MOE_QUANT_ONCE
#                               +3.2% c=4 aggregate, no extra memory
#   --cuda-graph-max-bs-decode 8  caps decode graph capture, frees memory, no loss
# Vendor cell (SGLang cookbook): TP1/EP1, FA4, page 128, mem-fraction 0.45,
# MAX_JOBS=4, DSpark 8 drafts. Use --vendor for that verbatim.
#
# Memory (measured on one Spark at mem-fraction 0.45): ~62.8 GiB used, ~58.8 GiB
# free, KV pool ~475K full tokens including the DSpark draft and conv state.
# Default context is 262K so two long sessions fit; raise toward 475K for a
# single long session, or raise --memfrac for more. 1M needs ~0.65.
# Heavy-session profile (agents): 360K ctx @ 0.85, DSpark on, graph bs 16 —
# leaves ~19 GiB on a 128 GiB Spark for OS + ambient services (~6-8 GiB).
# One value at a time per restart: unified memory is shared with the OS, and
# bumping memfrac and another knob in one restart is how a Spark OOM-cycles.
#
# DFlash 2 (Inco, optional): third-party, TP1-only, published numbers on H200
# (not GB10 — gate on a deterministic completion before trusting it). The
# drafter is incoai/Inkling-2-Mini-DFlash2 (0.5B BF16, Apache-2.0).
#
# Ruled out on GB10/sm_121 for this model: --kv-cache-dtype fp8_e4m3 (FA4 SM120
# rejects it), --inkling2-loop-share-cache (varloop checkpoints only),
# --bf16-gemm-backend cutedsl (SM100/103 only), flashinfer_cutedsl MoE runner.
# DSpark requires exactly 8 draft tokens in SGLang (7 in vLLM).
#
# Prefix caching: ON by default (SGLang radix cache) — requests sharing the same
# prefix (system prompt + repo context) are not reprocessed. --enable-metrics
# (default here) exposes cached_prompt_tokens_total so hits are observable;
# disable with --no-metrics.
#
# No YaRN knob for this checkpoint: text_config carries no rope_scaling or
# rope_theta at all — long context comes from its native relative-bias attention
# (rel_extent 1024) plus log-scaling (log_scaling_n_floor 8192). 1M is the
# trained maximum, so there is nothing for YaRN to extend; the cap is memory,
# not position encoding. Raise --memfrac (and --ctx) instead, or TP2 across
# both Sparks for a larger pool.
#
# Profiles: default = 262K @ 0.45 (measured pool ~475K), long = 475K @ 0.55,
# max = 1M @ 0.68 (tight; watch free -g), agents = 360K @ 0.85 DSpark on
# graph bs 16, cap 8 — heavy-session profile for >300K contexts. Note:
# DSpark on Spark showed no single-stream win in published measurements
# (37.8 vs 39.4 tok/s) and acceptance was 16-26% — the drafter costs pool
# and may not return it as speed. --no-dspark remains available.
# The pool size printed after startup is authoritative — the script warns if
# --ctx exceeds it.
#
# Overlay profile (--overlay): knapcio's SGLang speed overlays (24 import-time
# packages for the sglang inkling-2-mini image) — verify-width cap with
# dead-row expert skip, block verification, pico 12-bit BF16 GEMVs and
# certified greedy heads, GB10 MoE tile tables, packed 12-bit global KV store
# (~2.4M tokens), fused relative-bias prefill attention with glue fusion /
# loop-bank hoist / sliding-window prologue / sink gate, split-KV verify
# attention, NVFP4 scale codes, padding-row expert skip, DFlash2 prefix-tail /
# snapshots / prompt-copy agent levers and the stock tuned flags. Same class
# of optimizations as the TensorFold recipe's patches 0031-0037 / 0042 (those
# ideas were borrowed from knapcio's recipe; TensorFold rebuilt them in its
# own engine). The overlays are pinned to knapcio's image digest and refuse
# to load on a mismatched image (fail closed at start-up). This path is NOT
# re-measured in this repo — gate on a deterministic completion + a benchmark
# before trusting it in production.
#
# Usage:
#   ./deploy-inkling.sh up                     # tuned replica on this node
#   ./deploy-inkling.sh up --vendor            # vendor cookbook cell verbatim
#   ./deploy-inkling.sh up --profile long      # 475K context at memfrac 0.55
#   ./deploy-inkling.sh up --profile max       # 1M context at memfrac 0.68
#   ./deploy-inkling.sh up --profile agents    # 360K ctx @ 0.85, DSpark on, bs 16, cap 8
#   ./deploy-inkling.sh up --no-dspark --text-only
#   ./deploy-inkling.sh up --dflash               # Inco DFlash 2 drafter (TP1-only; H200-only numbers)
#   ./deploy-inkling.sh up --dflash --text-only          # text-only + DFlash
#   ./deploy-inkling.sh up --overlay              # overlay profile (pinned image, page 128, packed KV, DSpark)
#   ./deploy-inkling.sh up --overlay --dflash    # overlay profile + DFlash2 drafter (TP1-only)
#   ./deploy-inkling.sh up --overlay --no-kv12s  # overlay profile, stock BF16 KV store
#   ./deploy-inkling.sh up --overlay --no-dspark # overlay profile without speculative decoding
#   ./deploy-inkling.sh up --overlay --dry-run   # print the overlay command only
#   ./deploy-inkling.sh up --drop-caches       # after a big download, if alloc fails
#   ./deploy-inkling.sh up --role head  --master-addr 169.254.10.1 --iface enp1s0f1np1 --hca rocep1s0f1
#   ./deploy-inkling.sh up --role worker --master-addr 169.254.10.1 --iface enp1s0f1np1 --hca rocep1s0f1
#   ./deploy-inkling.sh up --dry-run           # print the docker command only
#   ./deploy-inkling.sh diag                   # why isn't it answering?
#   ./deploy-inkling.sh status | logs | verify | down
#
# First start downloads ~20 GB of weights into $HOME/.cache/huggingface and then
# compiles sm_121 kernels, so allow 20-40 minutes on a cold cache; later starts
# reuse the mount and are much faster.
#
# Env overrides work too: PORT=30001 CTX=262144 ./deploy-inkling.sh up
set -euo pipefail

NAME="${NAME:-inkling}"
# user-set tracking — overlay defaults fill only the knobs the user left alone
USER_IMAGE=0; USER_PAGE=0; USER_MEMFRAC=0; USER_GRAPH_BS=0; USER_MAX_RUNNING=0; USER_KV12S=0; USER_MOEFUSE=0
[[ -n "${IMAGE+x}" ]]       && USER_IMAGE=1
[[ -n "${PAGE+x}" ]]        && USER_PAGE=1
[[ -n "${MEMFRAC+x}" ]]     && USER_MEMFRAC=1
[[ -n "${GRAPH_BS+x}" ]]    && USER_GRAPH_BS=1
[[ -n "${MAX_RUNNING+x}" ]] && USER_MAX_RUNNING=1
[[ -n "${KV12S+x}" ]]       && USER_KV12S=1
[[ -n "${MOEFUSE+x}" ]]     && USER_MOEFUSE=1
IMAGE="${IMAGE:-lmsysorg/sglang:inkling-2-mini}"
MODEL="${MODEL:-thinkingmachines/Inkling-2-Mini}"
SERVED_NAME="${SERVED_NAME:-inkling-2-mini}"
PORT="${PORT:-30000}"
CTX="${CTX:-262144}"
MEMFRAC="${MEMFRAC:-0.45}"
DSPARK="${DSPARK:-1}"
DRAFTS="${DRAFTS:-8}"
MOEFUSE="${MOEFUSE:-1}"
GRAPH_BS="${GRAPH_BS:-8}"
MAX_RUNNING="${MAX_RUNNING:-}"
DFLASH="${DFLASH:-0}"
DRAFT_MODEL="${DRAFT_MODEL:-incoai/Inkling-2-Mini-DFlash2}"
DRAFT_TOKENS="${DRAFT_TOKENS:-8}"
PATCH_DIR="${PATCH_DIR:-}"
MULTIMODAL="${MULTIMODAL:-1}"
if [[ -n "${SUDO_USER:-}" && "$SUDO_USER" != "root" ]]; then
  CACHE="${CACHE:-$(getent passwd "$SUDO_USER" | cut -d: -f6)/.cache}"
else
  CACHE="${CACHE:-$HOME/.cache}"
fi
: "${PATCH_DIR:=$CACHE/dflash}"
TP="${TP:-1}"
ROLE="${ROLE:-replica}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-25000}"
IFACE="${IFACE:-}"
HCA="${HCA:-}"
WAIT="${WAIT:-1800}"
ATTN="${ATTN:-fa4}"
PAGE="${PAGE:-16}"
METRICS="${METRICS:-1}"
EP_FLAG="${EP_FLAG:---ep}"          # older SGLang builds use --ep-size
DROP_CACHES=0
DRY_RUN=0
PROFILE_USED=0
VENDOR=0

# ---------- overlay profile (knapcio's SGLang speed overlays) ----------
# Opt-in. Defaults mirror knapcio's launch.sh (v2.9.x): the overlays are
# import-time patches for the stock sglang inkling-2-mini image, mounted
# read-only and verified fail-closed at start-up. They refuse to load on a
# mismatched image, so the overlay pins the image to knapcio's digest.
OVERLAY="${OVERLAY:-0}"
OVERLAY_DIR="${OVERLAY_DIR:-$CACHE/overlay}"
OVERLAY_COMMIT="${OVERLAY_COMMIT:-426bc928f46a245212f72f2dfe776283b80307da}"  # knapcio main, Nov 2026
OV_DEFAULT_IMAGE="${OV_DEFAULT_IMAGE:-lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de}"
KV12S="${KV12S:-0}"                 # packed global KV store (knapcio "KV12S"). Use --no-kv12s for the stock BF16 store
DFLASH2_DIR="${DFLASH2_DIR:-$CACHE/Inkling-2-Mini-DFlash2}"
DFLASH2_REVISION="${DFLASH2_REVISION:-4f9088ea66c21f2b99ed657d1941c306b03e84d2}"
DFLASH2_SHA256="${DFLASH2_SHA256:-14223ae2f3aa1d661da67cf0143ec33070d952a6e28a119e6cec64fcc0bebe50 sglang_inkling_dflash2.py
d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa config.json
217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee model.safetensors}"
LOAD_NOMMAP="${LOAD_NOMMAP:-0}"     # one-pass checkpoint read (large frees go straight back to the OS)

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }

usage() { awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$0"; }

# ---------- arg parsing ----------
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then usage; exit 0; fi
CMD="${1:-up}"
[[ $# -gt 0 ]] && shift || true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)        DRY_RUN=1 ;;
    --no-dspark)      DSPARK=0 ;;
    --text-only)      MULTIMODAL=0 ;;
    --ctx)            CTX="$2"; shift ;;
    --memfrac)        MEMFRAC="$2"; USER_MEMFRAC=1; shift ;;
    --profile)
      PROFILE_USED=1
      case "$2" in
        default) CTX=262144;  MEMFRAC=0.45 ;;
        long)    CTX=475000;  MEMFRAC=0.55 ;;
        max)     CTX=1048576; MEMFRAC=0.68 ;;
        agents)  CTX=360000;  MEMFRAC=0.85; GRAPH_BS=16; MAX_RUNNING=8; USER_GRAPH_BS=1; USER_MAX_RUNNING=1 ;;
        *) die "profile must be default|long|max|agents" ;;
      esac
      # a profile is an explicit user choice of ctx+memfrac (+knobs)
      USER_MEMFRAC=1
      shift ;;
    --port)           PORT="$2"; shift ;;
    --name)           NAME="$2"; shift ;;
    --model)          MODEL="$2"; shift ;;
    --image)          IMAGE="$2"; USER_IMAGE=1; shift ;;
    --role)           ROLE="$2"; shift ;;
    --tp)             TP="$2"; shift ;;
    --master-addr)    MASTER_ADDR="$2"; shift ;;
    --master-port)    MASTER_PORT="$2"; shift ;;
    --iface)          IFACE="$2"; shift ;;
    --hca)            HCA="$2"; shift ;;
    --wait)           WAIT="$2"; shift ;;
    --attn)           ATTN="$2"; shift ;;
    --page)           PAGE="$2"; USER_PAGE=1; shift ;;
    --vendor)         PAGE=128; MOEFUSE=0; GRAPH_BS=0; USER_PAGE=1; USER_GRAPH_BS=1; VENDOR=1 ;;
    --dflash)         DFLASH=1; DSPARK=0 ;;
    --no-dflash)      DFLASH=0 ;;
    --no-moe-fuse)    MOEFUSE=0; USER_MOEFUSE=1 ;;
    --no-metrics)     METRICS=0 ;;
    --graph-bs)       GRAPH_BS="$2"; USER_GRAPH_BS=1; shift ;;
    --max-running-requests) MAX_RUNNING="$2"; USER_MAX_RUNNING=1; shift ;;
    --overlay)        OVERLAY=1 ;;
    --no-overlay)     OVERLAY=0 ;;
    --overlay-dir)    OVERLAY_DIR="$2"; shift ;;
    --overlay-commit) OVERLAY_COMMIT="$2"; shift ;;
    --no-kv12s)       KV12S=0; USER_KV12S=1 ;;
    --kv12s)          KV12S=1; USER_KV12S=1 ;;
    --dflash2-dir)    DFLASH2_DIR="$2"; shift ;;
    --drop-caches)    DROP_CACHES=1 ;;
    -h|--help)        usage; exit 0 ;;
    *) die "unknown flag: $1 (try --help)" ;;
  esac
  shift
done

# ---------- overlay defaults (only knobs the user did not set) ----------
EXTRA_ARGS=()

if [[ "$OVERLAY" == "1" ]]; then
  [[ "$ROLE" == "replica" ]] || die "--overlay is a single-node profile (no --role/--tp); drop --role to use it"
  (( PROFILE_USED )) && die "--profile is for the tuned profile; under --overlay use --memfrac/--graph-bs/--max-running-requests directly (overlay defaults: page 128, mem-fraction 0.89, graph bs 48)"
  (( VENDOR )) && die "--vendor (stock cookbook cell) is incompatible with --overlay"
  (( ! USER_KV12S )) && KV12S=1       # packed global KV store (knapcio's default)
  (( ! USER_MOEFUSE )) && MOEFUSE=0   # the fusion opts are the tuned profile's cell; the overlay ships its own target kernels
  (( ! USER_IMAGE ))         && IMAGE="$OV_DEFAULT_IMAGE"
  (( ! USER_PAGE ))          && PAGE=128       # fused prefill attention needs page 128
  (( ! USER_MEMFRAC )) && {
    if [[ "$DFLASH" == "1" && "$CTX" =~ ^[0-9]+$ && "$CTX" -gt 262144 ]]; then
      MEMFRAC=0.85             # long-context DFlash2 (prefill scratch is larger)
    elif [[ "$DFLASH" == "1" ]]; then
      MEMFRAC=0.88             # DFlash2 + prefill levers, up to 256K
    else
      MEMFRAC=0.89             # DSpark, packed store, static pools
    fi
  }
  (( ! USER_GRAPH_BS ))      && [[ "$KV12S" == "1" ]] && GRAPH_BS=48
  (( ! USER_MAX_RUNNING ))   && [[ "$KV12S" == "1" ]] && MAX_RUNNING=48
  LOAD_NOMMAP=1
  # the packing levers need the swa pool sized to the environment: 0.037 for the
  # packed store (knapcio, 48 requests), 0.05 for the stock BF16 store
  if [[ "$KV12S" == "1" ]]; then
    EXTRA_ARGS+=(--swa-full-tokens-ratio 0.037)
  else
    EXTRA_ARGS+=(--swa-full-tokens-ratio 0.05)
  fi
fi

# ---------- preflight ----------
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
  # current free vs. absolute minimum (weights + KV + headroom)
  local need
  need=$(awk -v c="$CTX" 'BEGIN{printf "%d", 22 + (c*55296/1073741824) + 8}')
  local avail total
  avail=$(free -g 2>/dev/null | awk '/^Mem:/{print $7}') || avail=""
  total=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}') || total=""
  if [[ -n "$avail" ]] && (( avail < need )); then
    log "WARN: only ${avail} GiB available; ~${need} GiB needed (weights+KV+headroom) before starting — stop other models or lower --ctx"
  fi
  # engine reserves MEMFRAC of TOTAL unified memory; the rest must survive OS
  # + other services (~6-8 GiB ambient here). Below ~12 GiB headroom it is how
  # a GB10 gets OOM-killed and needs a power cycle.
  if [[ -n "$total" ]]; then
    local headroom
    headroom=$(python3 -c "print(int(${total} * (1 - ${MEMFRAC})))" 2>/dev/null)
    if [[ -n "$headroom" ]] && (( headroom < 12 )); then
      die "mem-fraction ${MEMFRAC} leaves only ${headroom} GiB of ${total} GiB for OS + other services — lower --memfrac (default 0.45; 0.85 is the practical ceiling on a shared Spark)"
    fi
    log "memory: ${total} GiB total, ${headroom} GiB for OS + other services (mem-fraction ${MEMFRAC})"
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
    die "image architecture is '$arch', not arm64 — GB10 is aarch64. Use the multi-arch inkling-2-mini tag or build from PR #51926."
  fi
  log "image arch: $arch"
}

check_dflash_tp() {
  if [[ "$DFLASH" == "1" ]]; then
    (( TP == 1 )) || die "--dflash is TP1-only (the Inco patch raises for TP>1) — drop --role/--tp"
  fi
}

check_tp() {
  check_dflash_tp
  if [[ "$ROLE" != "replica" ]]; then
    (( TP > 1 )) || die "--role $ROLE needs --tp >= 2"
    [[ -n "$MASTER_ADDR" ]] || die "--master-addr required for --role $ROLE"
    [[ -n "$IFACE" ]]       || die "--iface required (the NIC carrying the QSFP link, e.g. enp1s0f1np1)"
    [[ -n "$HCA" ]]         || die "--hca required (RDMA device from 'ibv_devices', e.g. rocep1s0f1)"
    if (( ! DRY_RUN )); then
      [[ -e /dev/infiniband ]] || die "/dev/infiniband missing — RDMA passthrough is required for cross-node TP"
    fi
    case "$ROLE" in head) RANK=0 ;; worker) RANK=1 ;; *) die "role must be replica|head|worker" ;; esac
    log "WARN: cross-node TP for Inkling-2-Mini is not vendor-verified on GB10; gate on a deterministic completion"
  else
    RANK=0
  fi
}

# ---------- overlay profile (knapcio SGLang speed overlays) ----------
# Env switches mirror knapcio's launch.sh (v2.9.x). The overlays are mounted
# read-only into the container and imported via sitecustomize.py; they fail
# closed on a mismatched image. The overlay profile is a single-node profile.
INKLING_MOE_TILES="1@2304:swap_ab=1,tile_n=32,tile_k=256;1@1152:swap_ab=1,tile_n=32,tile_k=256;8@2304:swap_ab=1,tile_n=32,tile_k=256;8@1152:swap_ab=1,tile_n=32,tile_k=256;64@2304:swap_ab=0,tile_n=64,tile_k=256;64@1152:swap_ab=1,tile_n=32,tile_k=256"

overlay_run_args() {
  [[ "$OVERLAY" == "1" ]] || return 0

  RUN_ARGS+=(
    -v "$OVERLAY_DIR:/opt/inkling-overlay:ro"
    -e PYTHONPATH=/opt/inkling-overlay
    # target-side kernels (both profiles)
    -e INKLING_KERNELS="moe_tiles,qkvr_gemv"
    -e INKLING_MOE_TILES="$INKLING_MOE_TILES"
    -e INKLING_PICO12="dense,lmhead,stack1"
    -e INKLING_PREFILL="qkvr_split,bias_layout,quant_once,partial_bf16"
    -e INKLING_PREFILL_QKVR_OUT=strided
    -e INKLING_VATTN=1
    -e INKLING_ATTN="prefill_swa,prefill_global"
    -e INKLING_ATTN_GATE=all
    -e INKLING_PFUSE=all
    -e INKLING_PFUSE_HOIST=1
    -e INKLING_PROLOGUE=1
    -e INKLING_MOE2=tiles
    -e INKLING_SCODES=1
    -e INKLING_PADX=1
    -e INKLING_RSFIX=1
    -e INKLING_PROMPT_TOUCH=1
    -e INKLING_CERT_HEAD=1
    -e INKLING_CERT_WIDE=1
    -e INKLING_CERT_WIDE_STATS=0
    -e INKLING_WIDE="dense,lmhead"
    -e INKLING_WIDE_SCOPE=verify
    # packed global KV store (KV12S=1) or the side 12-bit pool (KV12S=0)
    # (DFlash2 always forces KV12=0: the side pool does not fit next to the draft)
    -e INKLING_KV12="$( [[ "$DFLASH" == "1" || "$KV12S" == "1" ]] && echo 0 || echo 1 )"
    -e INKLING_KV12_MAX_PAGES=2048
    -e INKLING_KV12S="$KV12S"
    -e INKLING_KV12S_OVERFLOW_HEADS=2048
    -e INKLING_KV12S_FALLBACK_PAGES=64
    # knapcio passes these unconditionally for every sglang profile
    -e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1
    -e SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1
    -e SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1
    -e SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1
    -e INKLING_VERIFY_CAP_REMAP=1
    -e INKLING_VERIFY_CAP_LOG_EVERY=0
    -e INKLING_DRAFT_HOTVOCAB_FILE="/opt/inkling-overlay/inkling_draftbytes/hotvocab/inkling2-mini-hot-r2.json")
  # packed store needs the static ragged verify mode (knapcio)
  if [[ "$KV12S" == "1" ]]; then
    RUN_ARGS+=(-e SGLANG_RAGGED_VERIFY_MODE=static
               -e INKLING_KV12S_POOL=static)
  fi

  if [[ "$DFLASH" == "1" ]]; then
    # DFlash2 drafter profile (knapcio's headline profile)
    RUN_ARGS+=(
      -e INKLING_VERIFY_CAP="dfpolicy:/opt/inkling-overlay/inkling_vcap/policies/df-SLDF2x.json,bsmax=8"
      -e INKLING_NOEXP=1
      -e INKLING_DFLASH_BYTES="mx8,mx8w,hot8"
      -e INKLING_DFLASH_PREFIX_TAIL=2048
      -e INKLING_DFLASH_PREFIX_TAIL_MAX_INPUT=4096
      -e INKLING_DFLASH_TAIL_SNAPSHOTS=8
      -e INKLING_DFLASH_TAIL_DEFER=1
      -e INKLING_DFLASH_PCOPY=12
      -e INKLING_DFLASH_PCOPY_MIN_CTX=8192
      -e INKLING_DFLASH_FUSED_ACCEPT=1
      # the draft ring + in-container sha256/patch (mounted at /draft by cmd_up)
      -e SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1
      -e DFLASH2_SHA256="$DFLASH2_SHA256")
    [[ "$KV12S" == "1" ]] && RUN_ARGS+=(-e INKLING_KV12S_DFLASH_SETTLE=shared)
  elif (( DSPARK )); then
    # model's own DSpark profile (knapcio's v2.7.2 profile)
    RUN_ARGS+=(
      -e INKLING_VERIFY_CAP="policy:/opt/inkling-overlay/inkling_vcap/policies/r2-theta004.json,bsmax=16"
      -e INKLING_DRAFT_BYTES="gemv,fold8,head8,draftmx8,hotvocab:65536,hotbase,wide8,w8tile,rnnhoist"
      -e INKLING_VERIFY_CAP_FASTPROBS=1
      -e INKLING_VERIFY_CAP_FUSED_ACCEPT=1
      -e INKLING_NOEXP=1
      -e INKLING_DRAFT_RNNHOIST_MAX_BS=32)
  fi

  if [[ "$LOAD_NOMMAP" == "1" ]]; then
    RUN_ARGS+=(-e MALLOC_MMAP_THRESHOLD_=1048576)
  fi
}

# ---------- command builders ----------
build_run_args() {
  RUN_ARGS=(run -d --name "$NAME" --restart unless-stopped
    --gpus all --network host --ipc host --shm-size 16g
    --ulimit memlock=-1 --ulimit stack=67108864
    -e MAX_JOBS=4
    -e HF_HUB_DISABLE_XET=1
    -v "$CACHE:/root/.cache")

  if (( MOEFUSE )); then
    RUN_ARGS+=(
      -e SGLANG_FLASHINFER_MOE_FUSED_FINALIZE=1
      -e SGLANG_OPT_MOE_QUANT_ONCE=1)
  fi

  # knapcio's overlay profile ships the DSV41/verify-bias flags in the overlay block
  if (( DSPARK )) && [[ "$OVERLAY" != "1" ]]; then
    RUN_ARGS+=(
      -e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1
      -e SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1
      -e SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1
      -e SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1)
  fi

  if [[ "$DFLASH" == "1" && "$OVERLAY" != "1" ]]; then
    RUN_ARGS+=(-v "$PATCH_DIR:/root/patches:ro")
  fi

  if [[ "$DFLASH" == "1" && "$OVERLAY" == "1" ]]; then
    # mount the pinned drafter directory read-only at /draft (the container
    # runs the incoai patch in-container, exactly like knapcio)
    RUN_ARGS+=(-v "$DFLASH2_DIR:/draft:ro")
  fi

  if [[ "$ROLE" != "replica" ]]; then
    RUN_ARGS+=(--device /dev/infiniband --cap-add IPC_LOCK
      -e NCCL_IB_HCA="$HCA"
      -e NCCL_IB_GID_INDEX=3
      -e NCCL_IB_DISABLE=0
      -e NCCL_NET=IB
      -e NCCL_SOCKET_IFNAME="$IFACE"
      -e GLOO_SOCKET_IFNAME="$IFACE"
      -e TP_SOCKET_IFNAME="$IFACE"
      -e NCCL_CUMEM_ENABLE=0
      -e NCCL_NVLS_ENABLE=0)
  fi

  overlay_run_args
}

build_server_args() {
  SRV_ARGS=(python3 -m sglang.launch_server
    --model-path "$MODEL"
    --served-model-name "$SERVED_NAME"
    --tp "$TP" "$EP_FLAG" "$TP"
    --attention-backend "$ATTN"
    --dtype bfloat16
    --page-size "$PAGE"
    --context-length "$CTX"
    --mem-fraction-static "$MEMFRAC"
    --grammar-backend xgrammar
    --reasoning-parser inkling
    --tool-call-parser inkling2
    --host 0.0.0.0
    --port "$PORT")

  if (( GRAPH_BS > 0 )); then
    SRV_ARGS+=(--cuda-graph-max-bs-decode "$GRAPH_BS")
  fi

  if [[ -n "$MAX_RUNNING" ]]; then
    SRV_ARGS+=(--max-running-requests "$MAX_RUNNING")
  fi

  (( MULTIMODAL )) && SRV_ARGS+=(--enable-multimodal)
  # LiteLLM cache-read counting: SGLang only populates
  # usage.prompt_tokens_details.cached_tokens with this flag (default off;
  # gated in the serving usage processor). Server-level arg — model-independent.
  SRV_ARGS+=(--enable-cache-report)
  (( METRICS )) && SRV_ARGS+=(--enable-metrics)

  if [[ "$DFLASH" == "1" ]]; then
    if [[ "$OVERLAY" == "1" ]]; then
      SRV_ARGS+=(--speculative-algorithm DFLASH
                 --speculative-draft-model-path /draft
                 --speculative-num-draft-tokens "$DRAFT_TOKENS"
                 --speculative-draft-attention-backend fa4
                 --speculative-use-block-verification)
    else
      SRV_ARGS+=(--speculative-algorithm DFLASH
                 --speculative-draft-model-path "$DRAFT_MODEL"
                 --speculative-num-draft-tokens "$DRAFT_TOKENS"
                 --speculative-draft-attention-backend fa4)
    fi
  elif (( DSPARK )); then
    SRV_ARGS+=(--speculative-algorithm DSPARK
               --speculative-num-draft-tokens "$DRAFTS")
    if [[ "$OVERLAY" == "1" ]]; then
      SRV_ARGS+=(--speculative-use-block-verification)
    fi
  fi

  if [[ "$OVERLAY" == "1" ]]; then
    SRV_ARGS+=(--max-mamba-cache-size 512 --max-prefill-tokens 8192)
    SRV_ARGS+=(${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
  fi

  if [[ "$LOAD_NOMMAP" == "1" ]]; then
    SRV_ARGS+=(--weight-loader-disable-mmap)
  fi

  if [[ "$ROLE" != "replica" ]]; then
    SRV_ARGS+=(--nnodes 2 --node-rank "$RANK" --dist-init-addr "${MASTER_ADDR}:${MASTER_PORT}")
  fi
}

# ---------- DFlash preflight ----------
ensure_dflash_patch() {
  if [[ "$DFLASH" != "1" ]]; then return 0; fi
  mkdir -p "$PATCH_DIR"
  local patch_file="$PATCH_DIR/sglang_inkling_dflash2.py"
  if [[ ! -s "$patch_file" ]]; then
    log "downloading DFlash 2 compatibility patch into $PATCH_DIR"
    if ! curl -sLf --max-time 120 -o "$patch_file" \
        "https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/raw/main/sglang_inkling_dflash2.py"; then
      die "could not download the Inco DFlash 2 patch — place sglang_inkling_dflash2.py in $PATCH_DIR yourself (see the model page)"
    fi
  fi
  if ! grep -q 'sglang_inkling_dflash2\|def apply' "$patch_file" 2>/dev/null; then
    die "patch file $patch_file does not look like the Inco DFlash 2 integration — refusing to apply it"
  fi
  log "DFlash 2 patch present: $patch_file ($(wc -c < "$patch_file") bytes)"
}

# ---------- overlay preflight ----------
# The overlay comes from knapcio/Inkling-2-Mini-1x-DGX-Spark (MIT), pinned by
# commit. It is fetched at start-up (there is no bundled copy in this repo) and
# fails closed: the overlays refuse to load on a mismatched image at start-up.
ensure_overlay() {
  if [[ -f "$OVERLAY_DIR/sitecustomize.py" && -f "$OVERLAY_DIR/.commit" \
        && "$(cat "$OVERLAY_DIR/.commit")" == "$OVERLAY_COMMIT" ]]; then
    log "overlay present: $OVERLAY_DIR (commit $OVERLAY_COMMIT)"
    return 0
  fi
  mkdir -p "$CACHE"
  local cache_tmp; cache_tmp=$(mktemp -d "${CACHE}/overlay-fetch.XXXXXX" 2>/dev/null) \
    || die "could not create a temp dir under $CACHE (is $CACHE writable?)"
  log "fetching knapcio's SGLang overlays (commit $OVERLAY_COMMIT, ~1 MB) into $OVERLAY_DIR"
  if ! curl -fsSL --max-time 900 -o "$cache_tmp/overlay.tar.gz" \
      "https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark/archive/${OVERLAY_COMMIT}.tar.gz"; then
    rm -rf "$cache_tmp"
    die "could not fetch knapcio's overlay repo — network blocked? set OVERLAY_DIR=/path/to/overlay (git clone knapcio/Inkling-2-Mini-1x-DGX-Spark && cp -r <repo>/overlay \$OVERLAY_DIR) and rerun"
  fi
  if ! tar -xzf "$cache_tmp/overlay.tar.gz" -C "$cache_tmp"; then
    rm -rf "$cache_tmp"
    die "overlay tarball extraction failed ($cache_tmp/overlay.tar.gz)"
  fi
  local extract_dir; extract_dir=$(find "$cache_tmp" -mindepth 1 -maxdepth 1 -type d | head -1)
  [[ -n "$extract_dir" && -d "$extract_dir/overlay" ]] \
    || die "overlay layout: expected <extract>/overlay after extraction (found $extract_dir)"
  rm -rf "$OVERLAY_DIR"
  mkdir -p "$OVERLAY_DIR"
  cp -a "$extract_dir/overlay/." "$OVERLAY_DIR/"
  printf '%s\n' "$OVERLAY_COMMIT" > "$OVERLAY_DIR/.commit"
  rm -rf "$cache_tmp"
  log "overlay installed: $(find "$OVERLAY_DIR" -type f | wc -l) files, $(du -sh "$OVERLAY_DIR" | cut -f1)"
  # the files the overlay profile relies on (fail closed with a clear reason)
  for f in sitecustomize.py README.md \
           inkling_vcap/policies/r2-theta004.json \
           inkling_vcap/policies/df-SLDF2x.json \
           inkling_vcap/policies/df-SLDF1-sm.json \
           inkling_draftbytes/hotvocab/inkling2-mini-hot-r2.json; do
    [[ -f "$OVERLAY_DIR/$f" ]] || die "overlay at $OVERLAY_DIR is missing $f — wrong revision? set OVERLAY_COMMIT to a commit that contains it"
  done
}

# The DFlash2 drafter for the overlay profile is a pinned, sha256-checked
# three-file directory (incoai, Apache-2.0) — the same files knapcio verifies
# inside the container. Local fetch + local check keep a failing start cheap.
ensure_dflash2_drafter() {
  if [[ "$DFLASH" != "1" || "$OVERLAY" != "1" ]]; then return 0; fi
  mkdir -p "$DFLASH2_DIR"
  for file in sglang_inkling_dflash2.py config.json model.safetensors; do
    if [[ ! -s "$DFLASH2_DIR/$file" ]]; then
      log "downloading DFlash2 drafter file $file (pinned revision $DFLASH2_REVISION)"
      if ! curl -fsSL --max-time 1500 -o "$DFLASH2_DIR/$file" \
          "https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/resolve/${DFLASH2_REVISION}/$file"; then
        die "could not download $file from incoai/Inkling-2-Mini-DFlash2 — place config.json, model.safetensors and sglang_inkling_dflash2.py in $DFLASH2_DIR yourself (see the model page)"
      fi
    fi
  done
  (cd "$DFLASH2_DIR" && printf '%s\n' "$DFLASH2_SHA256" | sed 's/ /  /' | sha256sum -c --quiet -) \
    || die "DFlash2 drafter files in $DFLASH2_DIR do not match the pinned sha256 — refusing to start"
  log "DFlash2 drafter present (pinned revision $DFLASH2_REVISION, sha256-checked)"
}

# ---------- subcommands ----------
cmd_up() {
  check_tp
  build_run_args
  build_server_args

  if (( DRY_RUN )); then
    if [[ "$DFLASH" == "1" && "$OVERLAY" == "1" ]]; then
      echo "docker $(printf '%q ' "${RUN_ARGS[@]}") --entrypoint bash $IMAGE -c '<sha256 check; python3 -I /draft/sglang_inkling_dflash2.py; exec \"\$@\">' dflash2 $(printf '%q ' "${SRV_ARGS[@]}")"
    elif [[ "$DFLASH" == "1" ]]; then
      echo "docker $(printf '%q ' "${RUN_ARGS[@]}") $IMAGE bash -c 'python3 /root/patches/sglang_inkling_dflash2.py && exec \"\$@\"' _ $(printf '%q ' "${SRV_ARGS[@]}")"
    else
      echo "docker $(printf '%q ' "${RUN_ARGS[@]}") $IMAGE $(printf '%q ' "${SRV_ARGS[@]}")"
    fi
    return 0
  fi

  if [[ "$OVERLAY" == "1" ]]; then
    ensure_overlay
    ensure_dflash2_drafter
  else
    ensure_dflash_patch
  fi

  have_docker || die "docker daemon not reachable (on DGX Spark try: sudo docker ...)"
  check_port
  check_memory
  check_image_arch

  if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    log "removing existing container $NAME"
    docker rm -f "$NAME" >/dev/null
  fi

  if (( DROP_CACHES )); then
    if [[ $EUID -eq 0 ]]; then
      sync && echo 1 > /proc/sys/vm/drop_caches && log "dropped page cache"
    else
      log "WARN: --drop-caches needs root; skipping"
    fi
  fi

  log "starting $NAME (role=$ROLE tp=$TP ctx=$CTX memfrac=$MEMFRAC page=$PAGE graphbs=$GRAPH_BS dspark=$DSPARK dflash=$DFLASH overlay=$OVERLAY)"
  if [[ "$DFLASH" == "1" && "$OVERLAY" == "1" ]]; then
    # knapcio's dflash2 container entry: sha256 check + patch install in-container, then exec
    docker "${RUN_ARGS[@]}" --entrypoint bash "$IMAGE" -c '
      (cd /draft && printf "%s\n" "$DFLASH2_SHA256" | sed "s/ /  /" | sha256sum -c --quiet -) || {
        echo "DFlash2 drafter files do not match the pinned sha256" >&2; exit 1; }
      python3 -I /draft/sglang_inkling_dflash2.py > /tmp/dflash-patch.log && exec "$@"
    ' dflash2 "${SRV_ARGS[@]}" >/dev/null
  elif [[ "$DFLASH" == "1" ]]; then
    docker "${RUN_ARGS[@]}" "$IMAGE" bash -c 'python3 /root/patches/sglang_inkling_dflash2.py > /tmp/dflash-patch.log && exec "$@"' _ "${SRV_ARGS[@]}" >/dev/null
  else
    docker "${RUN_ARGS[@]}" "$IMAGE" "${SRV_ARGS[@]}" >/dev/null
  fi
  log "host networking: no PORTS entry in 'docker ps' is expected; the server binds 0.0.0.0:${PORT} on this host"

  sleep 3
  if ! is_up; then
    dump_logs 60 >&2
    die "container exited immediately — see logs above"
  fi

  if (( WAIT > 0 )); then
    local t0=$SECONDS last_note=0 tail_line
    log "waiting up to ${WAIT}s (cold start downloads ~20 GB then compiles sm_121 kernels)"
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
  cmd_pool_report || true
}

cmd_pool() {
  docker logs "$NAME" 2>&1 | grep -aoE 'context_len=[0-9]+|max_total_num_tokens=[0-9]+' | tail -2 || true
}

cmd_pool_report() {
  local pool
  pool=$(docker logs "$NAME" 2>&1 | grep -aoE 'max_total_num_tokens=[0-9]+' | tail -1 | cut -d= -f2)
  [[ -z "$pool" ]] && return 0
  echo "KV pool: ${pool} tokens"
  if (( CTX > pool )); then
    log "WARN: --ctx ${CTX} exceeds the KV pool (${pool}); requests longer than ${pool} will be rejected — lower --ctx or raise --memfrac"
  else
    echo "single-session context: up to ${pool} tokens (current --ctx ${CTX})"
    if (( CTX > 0 )); then
      local sessions
      sessions=$(( pool / CTX ))
      echo "sessions at --ctx ${CTX}: ~${sessions} per replica"
    fi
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
  cmd_pool
  cmd_pool_report || true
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
  echo "== progress markers (last 2000 log lines) =="
  dump_logs 2000 | grep -aiE 'download|loading|weight|compile|jit|capture|cuda graph|uvicorn|listening|server started|error|traceback|out of memory|oom|killed' | tail -20 \
    || echo "(none found)"
  echo
  echo "== last 40 lines =="
  dump_logs 40
}

cmd_logs() { docker logs -f --tail 120 "$NAME"; }

cmd_verify() {
  curl -sS "http://127.0.0.1:${PORT}/v1/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"${SERVED_NAME}\",\"prompt\":\"The capital of France is\",\"max_tokens\":12,\"temperature\":0}"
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
