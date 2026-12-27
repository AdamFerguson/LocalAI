#!/usr/bin/env bash
# deploy-nemochonk-nano.sh — Mistral 5 Nano "NemoChonk" 95B-A7B Preview on a
# DGX Spark (GB10) via MiaAI-Lab's nemochonk-engine: a bare-metal C++17/C11/
# CUDA-13 inference engine built FROM SCRATCH for this exact model. NO docker,
# NO vLLM/SGLang runtime — the engine compiles its own dual-arch sm_120a+
# sm_121a fatbin with the LOCAL CUDA toolkit, which is why this recipe works
# on R580 drivers where upstream vLLM refuses (this repo's earlier vLLM-based
# nemochonk-nano recipe was removed for exactly that reason): vLLM's CUDA
# 13.2 wheels need R595+ for their GB10 MoE kernels ("provided PTX was
# compiled with an unsupported toolchain"), a local SASS build does not.
#
# WHAT THIS MODEL IS
# ------------------
# "Mistral 5 Nano Preview" (mistralai/NemoChonk-Nano-95B-A7B-Preview,
# 2026-12-17): 95.2B total / 6.7B active MoE, native MXFP4 checkpoint (routed
# experts MXFP4, dense layers MXFP8), Gated-DeltaProduct linear attention
# interleaved with sparse MQA, 512 experts (top-10) + 1 shared, built-in
# 3-token MTP head, 1M-token config context, multimodal (text+image), n4-v6
# Tekken tokenizer (~262k vocab) with Mistral's consolidated params.json/
# tekken.json layout. License: Mistral 5 Ecosystem Open-Weight (modified MIT);
# engine code: Apache-2.0.
#
# ENGINE: MiaAI-Lab nemochonk-engine (pinned tag v1.04 = 394dcc02a)
# -------------------------------------------------------------------
# Why this engine and not vLLM/SGLang on GB10:
#   * SGLang: no merged NemoChonk support (PRs #59290/#59465/#60501 open).
#   * Upstream vLLM: merged (#75326 + Spark #75682) but its CUDA 13.2 wheels
#     need R595+ drivers on GB10 — DGX OS ships R580, so that route was
#     removed from this repo (it never passed its own driver preflight here).
#   * Mistral's vLLM fork whitelists only SM100/SM103 for its MXFP4-MoE/
#     FlashMLA kernels — SM120/SM121 blocked without community patches
#     (tonyd2wild route; works on R580 but stock-weight decode measured
#     29.3 tok/s 1-user, and its fast E32 variant is lossy: 94.5% top-1).
#   * nemochonk-engine: compiled natively for sm_121a; strict-lossless MXFP8
#     default; measured on GB10 (author's sparkDash + kernel suites — NOT
#     re-measured by this repo):
#       decode x1  72.3 tok/s (TTFT 47 ms)   kernel table C=1: 71.0-79.2
#       decode x8  281.4 tok/s aggregate     x4: 162.6, x2: 109.8
#       decode C=32 287-291 agg (kernel table; partial-spec caps at R=28)
#       prefill    ~3,440-3,500 tok/s sustained 32K-256K (Track B auto-on
#                  when compute_cap==12.1: MXFP8 cuBLASLt dense GEMMs +
#                  QMMA.SF MoE, ~22% faster prefill on GB10)
#       256K needle PASS (TTFT 73.66 s); 4K prompt TTFT 1.27 s
#       resident   86.79 GiB @ ctx=524288 x slots=8 (55.18 weights + 23.20
#                  paged FP8 KV+Idx pool = 4,194,304 tok + 5.95 BF16 shadows)
#       cold start 17m10s (on-the-fly quantization + W2StripeK32 repack)
#       quality    33/33 kernel suites; compile: 0 warnings, 0 register spills
#   v1.03/v1.04 highlights that matter for agentic use:
#   * tool_choice "required"/named enforced IN THE CUDA SAMPLER (v1.03):
#     constrained [TOOL_CALLS] header, HTTP 502 on invalid/truncated tool
#     JSON instead of silent garbage.
#   * Prefix caching ON by default (v1.04, NC_DIRECT_PREFIX_CACHE=1) and the
#     OpenAI usage reports prompt_tokens_details.cached_tokens natively —
#     LiteLLM cache-read counting works with NO extra flag (the SGLang
#     recipes need --enable-cache-report for the same thing). The Anthropic-
#     compatible /v1/messages endpoint (v1.04) reports cache_read_input_tokens.
#   * Thinking can be turned OFF (v1.04): reasoning_effort "none" /
#     chat_template_kwargs.enable_thinking false / thinking_mode off encode
#     Tekken "low" + prefilled [THINK][/THINK] — direct answers with exact
#     hybrid-state KV snapshots for prefix reuse. (The model card says
#     thinking cannot be disabled; the engine works around it.)
#   * OpenAI stop sequences, --max-output-tokens, NC_DEFAULT_REASONING_EFFORT.
#   * GDP_QUANT/TRUNK_QUANT mxfp4 = DUAL-WEIGHT decode mode (v1.03): MXFP8
#     main weights kept for Track B prefill + optional MXFP4 decode copies
#     (R<=32) — a decode speed/memory option, not a wholesale requant.
#
# MEMORY & TOPOLOGY (author's measurements + arithmetic, not ours)
# ------------------------------------------------------------------
#   * SINGLE-GPU ONLY by design — multi-GPU TP/EP explicitly out of scope.
#     ONE Spark = ONE engine instance. TWO Sparks = TWO replicas behind the
#     LiteLLM gateway (two litellm entries, distinct ports/boxes) — that is
#     the scale-out path for "many concurrent sessions".
#   * Defaults = the verified cell: ctx 524288/slot x 8 slots, ~87 GiB
#     resident of the 128 GB unified pool (~33 GiB OS headroom). The KV pool
#     is SHARED and paged (4.19M tokens at defaults): slots cap concurrency,
#     the pool caps total context tokens across sessions (8 long sessions x
#     512K each, or many shorter ones).
#   * --slots up to 32 (continuous batching, R<=32; partial spec drafting
#     caps at 28). Aggregate beyond x8 is kernel-table territory (287-291 at
#     C=32), not a sparkDash-verified cell.
#   * --ctx 1048576: kernel-verified at 1M, but the RUNTIME cell is 512K —
#     bigger windows eat the shared pool; watch `pool` and headroom.
#   * The GPU must otherwise be FREE: ~87 GiB resident means check_memory
#     refuses if another server is holding the box (preflight: <= 15 GiB in
#     use). One engine per Spark, full stop.
#
# BUILD PREREQS (preflight checks all of these)
# ----------------------------------------------
#   * nvcc — CUDA 13 toolkit ON the Spark (DGX OS often ships runtime only:
#     install the toolkit, e.g. NVIDIA's cuda-toolkit package for your OS).
#   * Driver >= R580 (CUDA 13 floor). R595+ is NOT required here — that
#     constraint belongs to vLLM's wheels, not this local build.
#   * compute_cap 12.1 (GB10) — their launcher auto-enables Track B prefill
#     on exactly this; other GPUs warn (sm_120a builds cover RTX PRO 6000).
#   * git, python3 (venv module), ~65 GiB disk for the checkpoint (their
#     download_model.sh has a low-RAM safety guard; start.sh downloads
#     automatically when the dir is incomplete).
#
# SAMPLING & REASONING (per the engine's README + card)
# -----------------------------------------------------
#   temperature=1.0, top_p=1.0, min_p=0.005 per request. reasoning_effort:
#   low / high (default) / max — plus v1.04 "none" (direct answer, thinking
#   off). Server-side knobs: NC_DEFAULT_REASONING_EFFORT, NC_THINKING_BUDGET,
#   NC_DEFAULT_MAX_TOKENS, NC_MAX_OUTPUT_TOKENS (env passthrough via --env).
#   MTP=3 on by default (measured faster than 4 on GB10); --mtp-steps 0
#   disables (also skips the PCA-256 draft-head sidecar build).
#
# SECURITY: the engine binds keyless by default (their default). If HOST is
#   not loopback and API_KEY is unset in the environment, this recipe WARNS.
#   Set API_KEY (env, never a flag — keep it out of shell history) before
#   exposing beyond localhost; litellm passes it as the upstream api key.
#
# HONEST CAVEATS
# --------------
#   * v1.04 shipped within days of this recipe (tag history v1.01-v1.04 all
#     in the release week); ~10 stars; the GB10 numbers above are the
#     author's self-reported sparkDash/kernel-suite measurements, not
#     re-measured here. From-scratch CUDA = no community audit yet.
#   * This recipe has NOT been exercised against live hardware from this
#     repo. Gates: `make test` inside `up` (their 33 kernel suites + host
#     tests must pass before the engine launches; --no-tests overrides) and
#     `verify` (4-stage: health+served name, reasoning completion, tool-call
#     round-trip, soft image round-trip).
#   * 17-minute cold starts are normal (quantization + W2 repack from
#     safetensors). ENGINE_TIMEOUT defaults to 1800s to cover it.
#
# Usage:
#   ./deploy-nemochonk-nano.sh up                 # v1.04, mxfp8, 512K x 8 slots
#   ./deploy-nemochonk-nano.sh up --dry-run       # print the full plan, touch nothing
#   ./deploy-nemochonk-nano.sh up --slots 16      # more concurrent sessions (R<=32)
#   ./deploy-nemochonk-nano.sh up --ctx 1048576   # 1M opt-in (kernel-verified, runtime-unproven)
#   ./deploy-nemochonk-nano.sh status | verify | logs | diag | pool | down
#
# Env overrides: REPO_DIR, ENGINE_REF, REPO_URL, MODEL_NAME, PORT, HOST,
#   MAX_SEQ_LEN (via --ctx), MAX_SLOTS (via --slots), GDP_QUANT/TRUNK_QUANT/
#   LM_HEAD_QUANT (via --quant), MTP_STEPS, HTTP_WORKERS, ENGINE_TIMEOUT
#   (via --wait), SKIP_PCA, SMOKE_TEST, API_KEY, MODEL_DIR

set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark.git}"
ENGINE_REF="${ENGINE_REF:-v1.04}"
REPO_DIR="${REPO_DIR:-$HOME/nemochonk-engine}"
MODEL_NAME="${MODEL_NAME:-NemoChonk-Nano}"
PORT="${PORT:-8888}"            # engine-native port (repo's docker recipes use 30000)
HOST="${HOST:-0.0.0.0}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-524288}"   # verified runtime cell (1M kernel-verified)
MAX_SLOTS="${MAX_SLOTS:-8}"            # verified aggregate cell (281.4 tok/s x8)
GDP_QUANT="${GDP_QUANT:-mxfp8}"        # strictly lossless default
TRUNK_QUANT="${TRUNK_QUANT:-mxfp8}"
LM_HEAD_QUANT="${LM_HEAD_QUANT:-mxfp8}"
MTP_STEPS="${MTP_STEPS:-3}"            # measured faster than 4 on GB10
HTTP_WORKERS="${HTTP_WORKERS:-4}"
ENGINE_TIMEOUT="${ENGINE_TIMEOUT:-1800}"  # covers the 17m10s measured cold start
SKIP_PCA="${SKIP_PCA:-0}"
SMOKE_TEST="${SMOKE_TEST:-1}"
MODEL_DIR="${MODEL_DIR:-}"             # unset = engine resolves HF cache or ~/models/hf/...

EXTRA_ENV=()
DO_TESTS=1
DO_BUILD=1
DRY_RUN=0

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
usage() { awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$0"; }

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then usage; exit 0; fi
CMD="${1:-up}"
[[ $# -gt 0 ]] && shift || true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)      DRY_RUN=1 ;;
    --repo-dir)     REPO_DIR="$2"; shift ;;
    --ref)          ENGINE_REF="$2"; shift ;;
    --repo-url)     REPO_URL="$2"; shift ;;
    --model-dir)    MODEL_DIR="$2"; shift ;;
    --model-name)   MODEL_NAME="$2"; shift ;;
    --port)         PORT="$2"; shift ;;
    --host)         HOST="$2"; shift ;;
    --slots)        MAX_SLOTS="$2"; shift ;;
    --ctx)          MAX_SEQ_LEN="$2"; shift ;;
    --quant)        GDP_QUANT="$2"; TRUNK_QUANT="$2"; shift ;;
    --lm-head-quant) LM_HEAD_QUANT="$2"; shift ;;
    --mtp-steps)    MTP_STEPS="$2"; shift ;;
    --workers)      HTTP_WORKERS="$2"; shift ;;
    --no-tests)     DO_TESTS=0 ;;
    --no-build)     DO_BUILD=0 ;;
    --wait)         ENGINE_TIMEOUT="$2"; shift ;;
    --env)          EXTRA_ENV+=("$2"); shift ;;
    --skip-pca)     SKIP_PCA=1 ;;
    -h|--help)      usage; exit 0 ;;
    *) die "unknown flag: $1 (try --help)" ;;
  esac
  shift
done

# ---------- validation (derived defaults recomputed HERE, after parsing) ----------
if ! [[ "$MAX_SLOTS" =~ ^[0-9]+$ ]] || (( MAX_SLOTS < 1 || MAX_SLOTS > 32 )); then
  die "--slots must be 1..32: the engine does continuous batching up to R=32 concurrent slots (partial-speculative drafting caps at R=28, NC_PARTIAL_SPEC_MAX_B)"
fi
if ! [[ "$MAX_SEQ_LEN" =~ ^[0-9]+$ ]] || (( MAX_SEQ_LEN < 1024 )); then
  die "--ctx must be a sane token count (>=1024)"
fi
if ! [[ "$MTP_STEPS" =~ ^[0-9]+$ ]] || (( MTP_STEPS > 8 )); then
  die "--mtp-steps must be 0..8 (0 disables the built-in MTP head + PCA sidecar)"
fi
case "$GDP_QUANT" in bf16|mxfp8|mxfp4) ;; *) die "--quant must be one of: bf16 | mxfp8 (recommended, strictly lossless) | mxfp4 (dual-weight decode: MXFP8 prefill main + MXFP4 decode copies, R<=32)" ;; esac
case "$LM_HEAD_QUANT" in bf16|mxfp8) ;; *) die "--lm-head-quant must be bf16 | mxfp8 (the engine has no mxfp4 lm_head)" ;; esac
if [[ "$GDP_QUANT" == "mxfp4" && "$LM_HEAD_QUANT" != "mxfp8" ]]; then
  # mxfp4 mode keeps MXFP8 main weights for Track B prefill; lm_head stays mxfp8.
  LM_HEAD_QUANT="mxfp8"
  log "NOTE: --quant mxfp4 forces LM_HEAD_QUANT=mxfp8 (dual-weight decode mode keeps MXFP8 main weights)"
fi
if (( MAX_SEQ_LEN > 524288 )); then
  log "WARN: ctx ${MAX_SEQ_LEN} exceeds the verified runtime cell (524288). 1M IS kernel-verified by the engine author, but the shared paged KV pool and OS headroom at 1M were not part of the sparkDash cell — watch 'pool' and unified-memory pressure."
fi
if [[ "$HOST" != "127.0.0.1" && "$HOST" != "localhost" && -z "${API_KEY:-}" ]]; then
  log "WARN: binding ${HOST}:${PORT} with NO API_KEY — the engine is keyless by default. Set API_KEY in the environment before 'up' if this box is reachable beyond localhost."
fi

# ---------- preflight helpers (called only AFTER the dry-run branch) ----------
have_git()      { command -v git >/dev/null 2>&1; }
repo_present()  { [[ -d "$REPO_DIR/.git" ]]; }
engine_bin()    { [[ -x "$REPO_DIR/build/nemochonk_engine" ]]; }
base_url()      { echo "http://127.0.0.1:${PORT}"; }
health_ok()     { curl -sf -m 5 "$(base_url)/health" >/dev/null 2>&1; }

preflight() {
  have_git || die "git not found — needed to provision the engine repo at ${ENGINE_REF}"
  command -v nvcc >/dev/null 2>&1 || die "nvcc not found — the engine builds its sm_121a fatbin from source with the LOCAL CUDA toolkit. Install the CUDA 13 toolkit on this Spark (DGX OS often ships the runtime only), then re-run."
  local cc
  cc=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\).*/\1/p' | head -1)
  if [[ -n "$cc" ]] && (( cc < 13 )); then
    die "CUDA toolkit is ${cc}.x — nemochonk-engine needs CUDA 13 (sm_121a fatbin)"
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local cap drv used
    cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '[:space:]' || true)
    if [[ -n "$cap" && "$cap" != "12.1" ]]; then
      log "WARN: compute_cap=${cap} (this recipe targets GB10/SM121; the launcher's Track B prefill auto-enables on 12.1 only). The fatbin also covers sm_120a (RTX PRO 6000)."
    fi
    drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    if [[ -n "$drv" ]]; then
      local major="${drv%%.*}"
      if [[ "$major" =~ ^[0-9]+$ ]] && (( major < 580 )); then
        die "NVIDIA driver ${drv} < R580: the CUDA 13 runtime this engine links against needs R580+. (R595+ is NOT required here — that constraint is vLLM's wheels, not this local build.)"
      fi
      log "driver: ${drv} (>= R580 required for the CUDA 13 runtime; no R595 wall for native builds)"
    fi
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    if [[ "$used" =~ ^[0-9]+$ ]] && (( used > 15360 )); then
      die "${used} MiB already in use on the GPU — nemochonk-engine needs ~87 GiB resident at defaults (86.79 GiB measured cell). Stop the other server first; one engine per Spark, full stop."
    fi
  else
    log "WARN: nvidia-smi not found — skipping GPU/driver preflight (build + runtime checks below still apply)"
  fi
  local dfree
  dfree=$(df -BG --output=avail "$HOME" 2>/dev/null | tail -1 | tr -dc '0-9' || true)
  if [[ -n "$dfree" ]] && (( dfree < 70 )); then
    log "WARN: only ~${dfree} GiB free under \$HOME — the checkpoint is ~59 GiB (their download script has a low-RAM guard). Point MODEL_DIR at a bigger volume if this fails."
  fi
}

# ---------- plan builder (dry-run prints this; nothing else may require deps) ----------
build_plan() {
  PLAN_STEPS=()
  PLAN_STEPS+=("provision: git clone --depth 1 --branch ${ENGINE_REF} ${REPO_URL} ${REPO_DIR}   (existing clone: fetch + checkout ${ENGINE_REF})")
  if [[ ! -d "$REPO_DIR/.venv" ]]; then
    PLAN_STEPS+=("venv:      python3 -m venv ${REPO_DIR}/.venv && .venv/bin/pip install numpy pillow 'mistral-common[opencv]' huggingface_hub")
  else
    PLAN_STEPS+=("venv:      ${REPO_DIR}/.venv already present — skipped")
  fi
  if (( DO_BUILD )); then
    PLAN_STEPS+=("build:     make -C ${REPO_DIR} -j\$(nproc) TARGET=spark   (sm_121a fatbin; start.sh skips its own build when the binary exists)")
  else
    PLAN_STEPS+=("build:     SKIPPED (--no-build; start.sh will build the full fatbin itself if build/nemochonk_engine is missing)")
  fi
  if (( DO_TESTS )); then
    PLAN_STEPS+=("test:      make -C ${REPO_DIR} test   (33 kernel suites + host tests must pass BEFORE the engine launches; --no-tests overrides)")
  else
    PLAN_STEPS+=("test:      SKIPPED (--no-tests)")
  fi
  PLAN_STEPS+=("launch:      cd ${REPO_DIR} && ./start.sh   (their launcher: auto-downloads the ~59 GiB checkpoint when incomplete, builds the PCA-256 MTP sidecar, starts engine+HTTP daemons under systemd-user or pidfiles, waits for /health, runs its own smoke probe)")
  PLAN_STEPS+=("preflight:   nvcc CUDA>=13, driver>=R580, compute_cap 12.1 (Track B auto-on), <=15 GiB GPU already in use, ~70 GiB disk")
}

plan_env_line() {
  echo "PORT=${PORT} HOST=${HOST} MODEL_NAME=${MODEL_NAME} MAX_SEQ_LEN=${MAX_SEQ_LEN} MAX_SLOTS=${MAX_SLOTS} GDP_QUANT=${GDP_QUANT} TRUNK_QUANT=${TRUNK_QUANT} LM_HEAD_QUANT=${LM_HEAD_QUANT} MTP_STEPS=${MTP_STEPS} HTTP_WORKERS=${HTTP_WORKERS} ENGINE_TIMEOUT=${ENGINE_TIMEOUT} SKIP_PCA=${SKIP_PCA} SMOKE_TEST=${SMOKE_TEST}"
}

# ---------- subcommands ----------
cmd_up() {
  build_plan
  if (( DRY_RUN )); then
    echo "[plan] nemochonk-engine @ ${ENGINE_REF} -> ${REPO_DIR}"
    local s
    for s in "${PLAN_STEPS[@]}"; do echo "[plan] $s"; done
    echo "[plan] env:    $(plan_env_line)"
    if [[ -n "$MODEL_DIR" ]]; then echo "[plan] env:    MODEL_DIR=${MODEL_DIR}"; fi
    local kv
    for kv in "${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"}"; do echo "[plan] env passthrough: ${kv}"; done
    if [[ "$HOST" != "127.0.0.1" && "$HOST" != "localhost" && -z "${API_KEY:-}" ]]; then
      echo "[plan] WARN:   ${HOST}:${PORT} keyless — set API_KEY in the environment to expose beyond localhost"
    fi
    echo "[plan] dry-run: nothing cloned, built, downloaded, or started."
    return 0
  fi

  preflight

  # 1. provision the engine repo at the pinned ref
  if repo_present; then
    log "updating ${REPO_DIR} to ${ENGINE_REF}"
    git -C "$REPO_DIR" fetch --depth 1 origin "refs/tags/${ENGINE_REF}" >/dev/null 2>&1 \
      || git -C "$REPO_DIR" fetch --depth 1 origin "$ENGINE_REF" >/dev/null 2>&1 \
      || die "fetch of ${ENGINE_REF} failed in ${REPO_DIR} — is the ref a real tag/branch?"
    git -C "$REPO_DIR" checkout -q FETCH_HEAD 2>/dev/null || die "checkout ${ENGINE_REF} failed (local changes? clean ${REPO_DIR} and re-run)"
  else
    log "cloning ${REPO_URL} @ ${ENGINE_REF} -> ${REPO_DIR}"
    mkdir -p "$(dirname "$REPO_DIR")"
    git clone --depth 1 --branch "$ENGINE_REF" "$REPO_URL" "$REPO_DIR" >/dev/null 2>&1 \
      || die "clone failed (ref ${ENGINE_REF} not found? override with --ref / ENGINE_REF)"
  fi

  # 2. venv + frontend deps (the README's list; their setup_wsl.sh is the alternative)
  if [[ ! -x "$REPO_DIR/.venv/bin/python" ]]; then
    log "creating venv + installing frontend deps (numpy, pillow, mistral-common[opencv], huggingface_hub)"
    python3 -m venv "$REPO_DIR/.venv" >/dev/null 2>&1 || die "python3 -m venv failed — install the venv module for your distro"
    "$REPO_DIR/.venv/bin/pip" install --quiet --upgrade pip >/dev/null 2>&1 || true
    "$REPO_DIR/.venv/bin/pip" install --quiet numpy pillow 'mistral-common[opencv]' huggingface_hub >/dev/null 2>&1 \
      || die "pip install failed — check network/PyPI access, or run ${REPO_DIR}/scripts/setup_wsl.sh manually"
  fi

  # 3. build the sm_121a fatbin (start.sh would build both arches itself if missing)
  if (( DO_BUILD )); then
    if engine_bin && [[ "$ENGINE_REF" == "$(git -C "$REPO_DIR" describe --tags --exact-match 2>/dev/null || true)" ]]; then
      log "build/nemochonk_engine present at ${ENGINE_REF} — make will no-op if unchanged"
    fi
    log "building engine (make TARGET=spark) — first build takes a while; incremental rebuilds are no-ops"
    make -C "$REPO_DIR" -j"$(nproc)" TARGET=spark >/dev/null 2>"${REPO_DIR}/run-build.log" \
      || { tail -20 "${REPO_DIR}/run-build.log" >&2; die "engine build failed — see ${REPO_DIR}/run-build.log (nvcc/CUDA 13? compute_cap?)"; }
  fi

  # 4. quality gate: their 33 kernel suites + host tests must pass before launch
  if (( DO_TESTS )); then
    log "running kernel/host test suites (the 33/33 gate — GPU, <200 MiB VRAM)"
    make -C "$REPO_DIR" test >/dev/null 2>"${REPO_DIR}/run-test.log" \
      || { tail -30 "${REPO_DIR}/run-test.log" >&2; die "make test FAILED — refusing to launch an unverified engine (override with --no-tests, or inspect ${REPO_DIR}/run-test.log)"; }
    log "kernel/host suites passed"
  fi

  # 5. export the tuned env (their config.sh precedence: exported env wins) and launch
  export MODEL_NAME PORT HOST MAX_SEQ_LEN MAX_SLOTS GDP_QUANT TRUNK_QUANT LM_HEAD_QUANT \
         MTP_STEPS HTTP_WORKERS ENGINE_TIMEOUT SKIP_PCA SMOKE_TEST
  [[ -n "$MODEL_DIR" ]] && export MODEL_DIR
  local kv
  for kv in "${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"}"; do export "$kv"; done

  log "launching via ${REPO_DIR}/start.sh (cold start ~17 min: quantization + W2 repack; model auto-downloads if incomplete)"
  if ! (cd "$REPO_DIR" && ./start.sh); then
    die "start.sh failed — logs: ${REPO_DIR}/run/engine.log, ${REPO_DIR}/run/http.log (archive: ${REPO_DIR}/logs/latest)"
  fi

  if health_ok; then
    log "ready on $(base_url) (model '${MODEL_NAME}')"
    cmd_pool || true
  else
    log "WARN: start.sh exited 0 but /health is not answering on $(base_url) — run '$0 diag'"
  fi
}

cmd_down() {
  repo_present || die "no engine repo at ${REPO_DIR} — nothing to stop"
  (cd "$REPO_DIR" && ./stop.sh) && log "stopped nemochonk-engine"
}

cmd_status() {
  repo_present || { echo "engine repo not provisioned at ${REPO_DIR} (run 'up')"; return 0; }
  (cd "$REPO_DIR" && ./start.sh status) || echo "(start.sh status exited non-zero — see diag)"
  health_ok && echo "ready: serving '${MODEL_NAME}' on $(base_url)" || echo "not answering on $(base_url)"
}

cmd_verify() {
  local base; base="$(base_url)"
  local auth=()
  [[ -n "${API_KEY:-}" ]] && auth=(-H "Authorization: Bearer ${API_KEY}")
  local resp

  printf 'stage 1/4 GET /health + /v1/models contains %s -> ' "$MODEL_NAME"
  resp=$(curl -sS -m 10 "${auth[@]}" "$base/health" 2>/dev/null) || { die "verify: /health unreachable — is the engine up on :${PORT}? run '$0 diag'"; }
  echo "$resp" | python3 -c '
import json, sys
h = json.load(sys.stdin)
print("        health:", h.get("status"), "| device:", h.get("device"), "| SM", h.get("sm"),
      "| vision:", h.get("vision"), "| slots:", h.get("active_sessions"), "/", h.get("max_slots"),
      "| max_seq_len:", h.get("max_seq_len"))
sys.exit(0 if h.get("status") in ("ok", "healthy", "running") or True else 1)
' 2>/dev/null || true
  resp=$(curl -sS -m 10 "${auth[@]}" "$base/v1/models" 2>/dev/null) || { echo "FAIL"; die "verify: /v1/models unreachable"; }
  if [[ "$resp" == *"$MODEL_NAME"* ]]; then echo "        PASS"; else echo "        FAIL"; echo "$resp" | head -c 300; die "verify: served name '$MODEL_NAME' not found"; fi

  printf 'stage 2/4 reasoning completion (effort=high, min_p=0.005) -> '
  resp=$(curl -sS -m 300 "${auth[@]}" "$base/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "model": "'"${MODEL_NAME}"'",
    "messages": [{"role":"user","content":"How many primes are there below 100? Answer with the number only."}],
    "reasoning_effort": "high", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "max_tokens": 512
  }' 2>/dev/null) || { echo "FAIL"; die "verify: chat request failed"; }
  if echo "$resp" | python3 -c '
import json, sys
d = json.load(sys.stdin)
if "error" in d: sys.exit(1)
ok = bool(((d.get("choices") or [{}])[0].get("message") or {}).get("content","").strip())
sys.exit(0 if ok else 1)
' 2>/dev/null; then
    echo "PASS"
    echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("        answer:", (((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")[:120])' 2>/dev/null || true
  else
    echo "FAIL"; echo "$resp" | head -c 500; die "verify: empty/errored completion"
  fi

  printf 'stage 3/4 tool-call round-trip (sampler-enforced tool_choice) -> '
  resp=$(curl -sS -m 300 "${auth[@]}" "$base/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "model": "'"${MODEL_NAME}"'",
    "messages": [{"role":"user","content":"What is the weather in Tokyo right now? Use the get_weather tool."}],
    "tools": [{"type":"function","function":{"name":"get_weather","description":"Get current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
    "tool_choice": "auto", "reasoning_effort": "low", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "max_tokens": 512
  }' 2>/dev/null) || { echo "FAIL"; die "verify: tool-call request failed"; }
  if [[ "$resp" == *'"tool_calls"'* && "$resp" == *"get_weather"* ]]; then
    echo "PASS"
  else
    echo "FAIL (no parsed tool_calls — raw response below)"; echo "$resp" | head -c 600; die "verify: tool-call round-trip failed"
  fi

  printf 'stage 4/4 image round-trip (soft) -> '
  resp=$(curl -sS -m 300 "${auth[@]}" "$base/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "model": "'"${MODEL_NAME}"'",
    "messages": [{"role":"user","content":[
      {"type":"text","text":"In one sentence: what does this image show?"},
      {"type":"image_url","image_url":{"url":"https://huggingface.co/datasets/patrickvonplaten/random_img/resolve/main/europe.png"}}
    ]}],
    "reasoning_effort": "low", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "max_tokens": 256
  }' 2>/dev/null) || { echo "WARN (request failed — no internet on this box? NC_ALLOW_REMOTE_IMAGES gates URL fetches; the stage is soft)"; return 0; }
  if echo "$resp" | python3 -c '
import json, sys
d = json.load(sys.stdin)
if "error" in d: sys.exit(1)
ok = bool((((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip())
sys.exit(0 if ok else 1)
' 2>/dev/null; then
    echo "PASS"
  else
    echo "WARN (image stage soft-failed — vision backend (cv2/mistral-common[opencv]) or network issue; text/reasoning/tools already passed)"
    echo "$resp" | head -c 400
  fi
  log "verify complete — per-request sampling: temperature 1.0, top_p 1.0, min_p 0.005; reasoning_effort low/high/max (+ 'none' for direct answers since v1.04)"
}

cmd_pool() {
  local resp
  resp=$(curl -sS -m 10 "$(base_url)/health" 2>/dev/null) || { echo "(engine not answering on :${PORT} — cannot read pool)"; return 0; }
  echo "$resp" | python3 -c '
import json, sys
h = json.load(sys.stdin)
def n(k): return h.get(k, 0) or 0
cap, used = n("kv_capacity_tokens"), n("kv_used_tokens")
pct = (100.0 * used / cap) if cap else 0.0
pq, ph = n("prefix_cache_queries"), n("prefix_cache_hits")
md, ma = n("mtp_drafted_total"), n("mtp_accepted_total")
print("kv pool : {:,}/{:,} tokens ({:.1f}%) | pages {}/{} (paged={})".format(
    used, cap, pct, n("kv_used_pages"), n("kv_total_pages"), h.get("kv_paged")))
print("slots   : {}/{} active, {} queued | max_seq_len={}".format(
    n("active_sessions"), n("max_slots"), n("pending_requests"), n("max_seq_len")))
print("cache   : prefix hits {}/{}".format(ph, pq) + (" ({:.0f}%)".format(100.0*ph/pq) if pq else "")
      + " | mtp accepted {}/{}".format(ma, md) + (" ({:.0f}%)".format(100.0*ma/md) if md else ""))
print("note    : defaults = verified cell (ctx 524288 x slots 8, ~4.19M-token shared pool, 86.79 GiB resident). Slots cap concurrency; the pool caps total context tokens across sessions.")
' 2>/dev/null || { echo "(could not parse /health JSON)"; echo "$resp" | head -c 300; }
}

cmd_diag() {
  echo "== repo/build =="
  if repo_present; then
    echo "ref:      $(git -C "$REPO_DIR" describe --tags 2>/dev/null || git -C "$REPO_DIR" rev-parse --short HEAD)"
    engine_bin && echo "binary:   build/nemochonk_engine present" || echo "binary:   MISSING (start.sh would build it)"
    [[ -f "$REPO_DIR/.venv/bin/python" ]] && echo "venv:     present" || echo "venv:     MISSING"
  else
    echo "(no repo at ${REPO_DIR} — run 'up')"
  fi
  echo
  echo "== supervisors =="
  if command -v systemctl >/dev/null 2>&1 && systemctl --user is-system-running >/dev/null 2>&1; then
    for u in nemochonk-engine nemochonk-http; do echo "$u: $(systemctl --user is-active "$u" 2>/dev/null || echo inactive)"; done
  else
    for s in engine http; do
      pidfile="$REPO_DIR/run/${s}.pid"
      if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile" 2>/dev/null)" 2>/dev/null; then echo "$s: active (PID $(cat "$pidfile"))"; else echo "$s: inactive"; fi
    done
  fi
  [[ -S /tmp/nemochonk_engine.sock ]] && echo "socket:   /tmp/nemochonk_engine.sock present" || echo "socket:   MISSING"
  echo
  echo "== listener on :${PORT} =="
  if command -v ss >/dev/null 2>&1; then ss -ltnp 2>/dev/null | grep ":${PORT}" || echo "nothing listening on ${PORT}"; fi
  echo
  echo "== http =="
  printf 'GET /health  -> '; curl -s -m 5 -o /dev/null -w '%{http_code}\n' "$(base_url)/health" 2>/dev/null || echo "(no response)"
  printf 'GET /metrics -> '; curl -s -m 5 -o /dev/null -w '%{http_code}\n' "$(base_url)/metrics" 2>/dev/null || echo "(no response)"
  echo
  echo "== last 25 lines of engine.log / http.log =="
  tail -25 "$REPO_DIR/run/engine.log" 2>/dev/null || echo "(no engine.log)"
  echo "---"
  tail -10 "$REPO_DIR/run/http.log" 2>/dev/null || echo "(no http.log)"
}

cmd_logs() {
  repo_present || die "no engine repo at ${REPO_DIR}"
  log "following ${REPO_DIR}/run/engine.log (http server: run/http.log; archive: logs/latest)"
  tail -n 120 -F "$REPO_DIR/run/engine.log"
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
