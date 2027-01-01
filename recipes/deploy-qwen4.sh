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
# INSTALL CAVEAT (read first): Qwen4 support landed in official SGLang
# releases — the day-0 PR #55182 merged as split PRs, and v1.0.1 (2026-12-22)
# is the first release with it (qwen4/qwen4_moe checkpoints load as Qwen4-Exp
# per #55674). This script defaults to the release image
# `lmsysorg/sglang:v1.0.1` pinned by digest (arm64 manifest on GB10). The old
# day-0 image `lmsysorg/sglang:qwen4` (last pushed 2026-12-04) predates FP4 KV
# and Qwen4-Exp routing — legacy only, still reachable via --image. The
# DFlash2 hidden-state-capture taps are in NO published lmsysorg image (the
# cookbook warning stands) — the refusal guard below covers all lmsysorg/*
# images, day-0 or release.
#
# Checkpoints (separate repos, switch with --checkpoint). Default is nvfp4 + MTP
# (vendor DGX Spark cell, smallest footprint — see the research table below).
#   nvfp4 (default) RadixArk/Qwen4-35B-A3B-NVFP4 (third-party) ~44 GiB incl.
#                  ~19 GiB PLE table. --no-ple-offload-embedding (PLE in GPU) +
#                  mem-fraction 0.65 (the vendor cell; ~80 GiB engine budget on
#                  a 128 GB box). History: 0.85 OOM'd under concurrent
#                  multi-agent load; 0.75 was the measured-safe default on the
#                  pre-v1.0.1 stack (~32 GB free, no OOM) — but the v1.0.1 +
#                  FP4-KV + 4M-pin cell is heavier: v1.0.1 captures PREFILL
#                  CUDA graphs (~60 batch sizes up to bs 8192, outside the
#                  static budget), and on sol 2027-01-01 that combination left
#                  3 GiB available + swap in use at idle. 0.65 restores the
#                  vendor cell; the pool is budget-sized, so expect
#                  max_total_num_tokens to land below the 4M pin. Third-party
#                  checkpoint — unverified.
#   fp8            Qwen/Qwen4-35B-A3B-FP8  ~56 GiB incl. ~19 GiB PLE table. PLE
#                  stays in unified memory; mem-fraction 0.60 (None/MTP) / 0.65
#                  (DFlash2). Official checkpoint, verified cell, no NVMe
#                  dependency; more headroom than BF16.
#   bf16           Qwen/Qwen4-35B-A3B       ~106 GiB incl. ~38 GiB PLE table.
#                  File-backed PLE offload (--ple-offload-backend file, ~8 GiB
#                  resident-set cap) + mem-fraction 0.70. Verified cell, but
#                  highest fidelity and the least headroom; not re-measured.
#
# Research verdicts (SGLang cookbook, DGX Spark cells, vendor-verified):
#   Speculative decoding: default MTP (NEXTN 3/1/4). DFlash2 (opt-in via
#   --speculative dflash2) is faster on paper (AL ~4.35 at 40K context on
#   GB300, RadixArk model card) but requires an SGLang build with the Qwen4
#   hidden-state-capture taps (radixark/sglang-day0-qwen4 at e5465283) that
#   are in NO published lmsysorg image (day-0 `qwen4` tag or the v1.0.x
#   releases) — it fails during CUDA graph capture there. The draft also runs
#   BF16 KV (an FP4-KV target with a DFlash draft is supported by the engine
#   — the draft KV is forced to BF16 — but the taps wall is unchanged), and
#   the acceptance numbers are at ~40K context, not full 1M.
#   Cache settings: radix cache ON (default; only tight 32GB/16GB cells
#   disable it; RadixArk's own DFlash2 serving command disables it at 40K ctx).
#   --context-length defaults to 524,288 (512K) — the top of the measured
#   working range on a single Spark (512K inputs left ~5.9 GiB free; 1M is not
#   reachable / OOMs under concurrency — dev.classmethod DGX Spark notes).
#   Pass --ctx 1048576 to opt into the full native window on a quiet box.
#   --max-total-tokens defaults to 4,194,304 so the KV pool has a FIXED
#   absolute ceiling regardless of box state: mem-fraction-static is a fraction
#   of memory free at STARTUP, so the auto-sized pool swings wildly (measured
#   895k tokens on an empty box vs ~263k with another model loaded, BF16-class
#   KV). The pin is a CEILING — the real cap is the mem-fraction budget; the
#   engine reports the true pool as max_total_num_tokens at startup. On v1.0.1
#   with FP4 KV the 0.75 budget can reach the 4M ceiling (~8 max-length 512K
#   sessions); on BF16-class KV the budget caps below the pin and the old
#   math (~2 max-length sessions at a 1M pool) still binds. Pass
#   --max-total-tokens "" to restore free-memory sizing.
#   KV dtype: --kv-dtype defaults to auto — and on v1.0.1 + GB10 that now
#   resolves to FP4 KV. sglang #55684 (merged 2026-12-15, in v1.0.1) added
#   --kv-cache-dtype fp4_e4m3_block16 for Qwen4 QSA: Qwen4 was TRAINED with
#   FP4 KV (block-16 E2M1 + E4M3 scales), the pool stores ~1/4 the BF16 bytes
#   per token, and the Qwen4-Exp override defaults to it on Blackwell when
#   the checkpoint declares no KV recipe. The gate is is_blackwell =
#   capability major {10,11,12} — GB10 is (12,1), so it qualifies; the
#   RadixArk NVFP4 checkpoint declares NO kv_cache_quant_algo (verified in
#   its config.json — the only FP8 entry is the PLE embedding WEIGHTS), so
#   auto is not suppressed. Startup log to confirm: "Use fp4_e4m3_block16 KV
#   cache by default for Qwen4 on Blackwell" (cmd_pool reports it).
#     GB10 decode caveat — why this needs gating, not a flag flip: the fast
#   trtllm-gen sparse-decode route is SM100/SM120-exact only and explicitly
#   EXCLUDES SM121 ("silently corrupts long-context decode on SM121/GB10",
#   #36806 lineage), and the FP4 fast-decode kernel is SM120-only. On GB10
#   the FP4/FP8 pool is read through the packed varlen fallback with
#   dequant-to-BF16-scratch — correct by design, decode tok/s unmeasured.
#   One backend path also raises NotImplementedError("FP4 QSA KV is read
#   back from the cache") — multi-turn/prefix-reuse (radix cache is ON) must
#   be exercised, not assumed.
#     Gate any KV-dtype run on: (1) the FP4 default line + max_total_num_tokens
#   in the startup log, (2) a >=120K-token needle test (this chip's corruption
#   history lives at long context), (3) multi-turn prefix reuse, (4) decode
#   tok/s measured against the BF16-class baseline, (5) free -g under load —
#   i.e. `./deploy-qwen4.sh verify` plus the long-context and prefix checks.
#     Fallback ladder: --kv-dtype fp8_e4m3 (half of BF16, no FP4 read-back
#   guard) -> bf16/auto on the legacy day-0 image. Do NOT use the nvfp4 KV
#   FLAG (refused below): the old generic --kv-cache-dtype nvfp4 path still
#   crashes decode graph capture — it is a different dtype from the new
#   Qwen4-native fp4_e4m3_block16. The "native NVFP4" is the WEIGHTS, not KV.
#     Watch (open, not merged): #55441 defaults mamba_full_memory_ratio
#   0.9->0.4 for Qwen4-Exp — measured +35.7% KV pool on B300; Qwen4's GDN
#   state is the other big hybrid-pool consumer and stacks with this.
#   --max-running-requests: SGLang resets it to 48 when MTP is on and the flag
#   is unset (vendor warning) — always passed explicitly (default 16).
#   --oom-score-adj defaults to -900 so the host OOM killer targets other
#   containers first (sglang dies last); pair with earlyoom + a systemd
#   watchdog on the host so a crash self-heals (README "Surviving an OOM").
#   --mtp-steps (1|2|3, default 3) sets NEXTN num-steps (draft-tokens=steps+1).
#   Community data: MTP-2 beat MTP-3 by +15-25% on FP8+DFlash2 (rnijhara), and
#   MTP-1 was best under multi-user concurrency on vLLM (MhaWay) — acceptance
#   drops as batch grows. NOT re-measured on this NVFP4+MTP stack; try 2 then 1.
#   --env KEY=VAL (repeatable) passes extra env (e.g. SGLANG_*) into the
#   container for experiments such as a patched-image DFlash2 run.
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
# Memory: weights alone are ~44 GiB (NVFP4) against a 128 GB unified box;
# the engine budget at 0.65 (~80 GiB) leaves ~40 GB nominal for OS, ambient
# services, graphs and on-demand engine growth. The nominal formula is
# OPTIMISTIC: v1.0.1's prefill CUDA-graph ladder (~60 batch sizes) and FP4-KV
# growth land largely OUTSIDE the static reservation — sol measured 3 GiB
# available + swap in use at idle on 0.75 with the 4M pin (2027-01-01), vs
# the old stack's ~31 GB nominal at the same 0.75. If `free -g` under load
# still shows <12-15 GiB available at 0.65, the next lever is the prefill
# graph ladder, not more KV: `--disable-prefill-cuda-graph` (or a trimmed
# `--cuda-graph-bs-prefill`) — sol's own startup log showed ~18 GiB between
# available_gpu_mem at pool sizing and idle free. Change ONE knob per restart
# and re-check `free -g` — unified memory is shared with the OS, and stacking
# knobs is the documented path to an OOM kill.
#
# Usage:
#   ./deploy-qwen4.sh up                        # NVFP4 + MTP (default; vendor DGX Spark cell)
#   ./deploy-qwen4.sh up --checkpoint fp8       # FP8 + MTP (official checkpoint, more headroom)
#   ./deploy-qwen4.sh up --checkpoint bf16      # BF16 + MTP (max fidelity, file-backed PLE)
#   ./deploy-qwen4.sh up --speculative dflash2  # DFlash2 — needs custom SGLang build
#                                               (see README + the script's refusal guard)
#   ./deploy-qwen4.sh up --speculative none     # no speculative decoding
#   ./deploy-qwen4.sh up --ctx 1048576          # full 1M context (opt-in; OOMs under concurrency)
#   ./deploy-qwen4.sh up --kv-dtype fp4_e4m3_block16  # explicit FP4 KV (auto already picks it on v1.0.1)
#   ./deploy-qwen4.sh up --kv-dtype fp8_e4m3   # middle fallback (half of BF16, no FP4 read-back guard)
#   ./deploy-qwen4.sh up --image lmsysorg/sglang:qwen4  # legacy day-0 image (pre-FP4-KV)
#   ./deploy-qwen4.sh up --mtp-steps 2          # MTP-2 (NEXTN 2/1/3) — see header
#   ./deploy-qwen4.sh up --env SGLANG_FOO=1     # extra container env (repeatable)
#   ./deploy-qwen4.sh up --text-only            # disable multimodal serving
#   ./deploy-qwen4.sh up --dry-run              # print the container command
#   ./deploy-qwen4.sh up --wait 120             # readiness wait (default 1800s)
#   ./deploy-qwen4.sh status | logs | verify | down | diag | pool
#
# Env overrides: NAME, SERVED_NAME, PORT, CTX, MEMFRAC, IMAGE, MODEL,
# MAX_RUNNING, MAX_TOTAL_TOKENS, OOM_SCORE_ADJ, MTP_STEPS, KV_DTYPE, SPECULATIVE,
# CHECKPOINT, WAIT, METRICS, MULTIMODAL
set -euo pipefail

NAME="${NAME:-qwen4}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"
PORT="${PORT:-30000}"
CTX="${CTX:-524288}"
# v1.0.1 = first release with Qwen4 (as Qwen4-Exp) + FP4 KV; multi-arch index
# digest pinned so a moved tag can't silently change kernels. The arm64
# manifest on GB10 is sha256:f5dadc3465011967c98900d007ee02ae39e760fe1f79c788dfeebc9f4ca41af3.
IMAGE="${IMAGE:-lmsysorg/sglang:v1.0.1@sha256:a5e89fd879e37fe08dedf8f764c3a9af54a018350b5e316b73f4dea3942f1850}"
CHECKPOINT="${CHECKPOINT:-nvfp4}"
SPECULATIVE="${SPECULATIVE:-mtp}"
ACK_DFLASH2_TAPS="${ACK_DFLASH2_TAPS:-0}"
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
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS-4194304}"   # FP4-KV-class ceiling; explicit empty disables the pin
OOM_SCORE_ADJ="${OOM_SCORE_ADJ:--900}"
MTP_STEPS="${MTP_STEPS:-3}"
KV_DTYPE="${KV_DTYPE:-auto}"   # auto = FP4 KV on v1.0.1+GB10 (see header); fp4_e4m3_block16/fp8_e4m3/bf16 opt-ins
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
    --max-total-tokens) MAX_TOTAL_TOKENS="$2"; shift ;;
    --oom-score-adj) OOM_SCORE_ADJ="$2"; shift ;;
    --mtp-steps)   MTP_STEPS="$2"; shift ;;
    --kv-dtype)    KV_DTYPE="$2"; shift ;;
    --env)         EXTRA_ENV+=("$2"); shift ;;
    --wait)        WAIT="$2"; shift ;;
    --text-only)   MULTIMODAL=0 ;;
    --no-metrics)  METRICS=0 ;;
    --ack-dflash2-taps) ACK_DFLASH2_TAPS=1 ;;
    -h|--help)     usage; exit 0 ;;
    *) die "unknown flag: $1 (try --help)" ;;
  esac
  shift
done

# ---------- checkpoint presets ----------
checkpoint_default_memfrac() {
  case "$CHECKPOINT" in
    fp8)   [[ "$SPECULATIVE" == "dflash2" ]] && printf '%s' "0.65" || printf '%s' "0.60" ;;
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
  none|mtp|dflash2) ;;
  *) die "--speculative must be none|mtp|dflash2 (got '$SPECULATIVE')" ;;
esac

case "$MTP_STEPS" in
  1|2|3) ;;
  *) die "--mtp-steps must be 1|2|3 (got '$MTP_STEPS')" ;;
esac

# The old generic nvfp4 KV path crashes this model during decode CUDA-graph
# capture (open sglang bug) — distinct from the Qwen4-native fp4_e4m3_block16.
case "$KV_DTYPE" in
  nvfp4) die "--kv-dtype nvfp4 (the old generic path) crashes Qwen4-35B-A3B during decode graph capture — use auto (FP4 KV on v1.0.1), fp8_e4m3, or bf16; the Qwen4-native FP4 dtype is fp4_e4m3_block16" ;;
esac

# DFlash2 guard: the hidden-state capture taps are in NO published lmsysorg
# image (day-0 or release) — they need the radixark/sglang-day0-qwen4 build.
if [[ "$SPECULATIVE" == "dflash2" ]]; then
  if [[ "$CHECKPOINT" == "bf16" ]]; then
    die "no bf16 + dflash2 cell on DGX Spark (the vendor matrix has dflash2 on fp8/nvfp4 only) — use --checkpoint nvfp4 or --checkpoint fp8"
  fi
  if [[ "$IMAGE" == lmsysorg/sglang* && "$ACK_DFLASH2_TAPS" != "1" ]]; then
    cat >&2 <<'ERR'
error: --speculative dflash2 needs an SGLang build that captures the Qwen4
DFlash taps (radixark/sglang-day0-qwen4 at e5465283 — no published lmsysorg
image has them, day-0 `qwen4` tag or the v1.0.x releases). The draft runs
BF16 KV (an FP4-KV target is supported — the draft KV is forced to BF16),
and acceptance numbers are at ~40K context, not full 1M.

To proceed: build or pull that build and set --image / IMAGE, and pass
--ack-dflash2-taps. If you intend to run it on the published image, expect a
CUDA graph capture failure — that failure is the guardrail, not a typo.
ERR
    exit 1
  fi
fi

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
  # other ambient services (~10 GiB measured on luna, and it grows under load).
  # Below ~12 GiB headroom a shared GB10 gets OOM-killed and needs a power cycle.
  # Note: this formula is optimistic — the engine grows under load and sparkDash
  # free can run well below (1-MEMFRAC)*total. Check `free -g` under load.
  local total
  total=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}') || total=""
  [[ -z "$total" ]] && return 0
  local headroom
  headroom=$(python3 -c "print(int(${total} * (1 - ${MEMFRAC})))" 2>/dev/null)
  if [[ -n "$headroom" ]] && (( headroom < 12 )); then
    die "mem-fraction ${MEMFRAC} leaves only ${headroom} GiB of ${total} GiB for OS + services — lower --memfrac (default $(checkpoint_default_memfrac))"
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
    die "image architecture is '$arch', not arm64 — GB10 is aarch64. Use an arm64 lmsysorg/sglang:qwen4 manifest."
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
  [[ -n "$MAX_TOTAL_TOKENS" ]] && SRV_ARGS+=(--max-total-tokens "$MAX_TOTAL_TOKENS")
  [[ -n "$KV_DTYPE" ]] && SRV_ARGS+=(--kv-cache-dtype "$KV_DTYPE")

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
  # LiteLLM cache-read counting: SGLang only populates
  # usage.prompt_tokens_details.cached_tokens with this flag (default off;
  # gated in the serving usage processor). Server-level arg — model-independent.
  SRV_ARGS+=(--enable-cache-report)
  (( METRICS )) && SRV_ARGS+=(--enable-metrics)

  if [[ "$SPECULATIVE" == "mtp" ]]; then
    SRV_ARGS+=(--speculative-algorithm NEXTN
               --speculative-num-steps "$MTP_STEPS"
               --speculative-eagle-topk 1
               --speculative-num-draft-tokens $((MTP_STEPS + 1)))
  elif [[ "$SPECULATIVE" == "dflash2" ]]; then
    SRV_ARGS+=(--speculative-algorithm DFLASH
               --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2
               --speculative-dflash-block-size 8
               --speculative-draft-kv-cache-dtype bf16
               --speculative-use-block-verification)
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
  # Guard estimate is OPTIMISTIC: observed on luna that model usage grows under
  # load and sparkDash free runs well below (1-memfrac)*total. Check `free -g`
  # under load after startup, not just the formula.

  if [[ "$SPECULATIVE" == "dflash2" ]]; then
    log "NOTE: DFlash2 is an opt-in profile — custom SGLang build required (see header); acceptance measured at ~40K context"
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
    log "waiting up to ${WAIT}s (cold start downloads weights — ~44 GiB NVFP4 / ~56 GiB FP8 / ~106 GiB BF16 — then compiles kernels)"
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
  # KV dtype resolution: v1.0.1 logs the FP4-KV auto-default for Qwen4 on
  # Blackwell (incl. GB10/SM121); older builds log nothing here.
  local kvline
  kvline=$(docker logs "$NAME" 2>&1 | grep -aE 'Use fp4_e4m3_block16 KV cache by default|kv_cache_dtype=fp4_e4m3_block16|kv_cache_dtype.*fp4' | tail -1)
  [[ -n "$kvline" ]] && echo "KV dtype: ${kvline:0:160}"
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
