#!/usr/bin/env bash
# deploy-colab.sh — serve an open-weights model on a Google Colab GPU runtime
# with vLLM (OpenAI-compatible API), provisioned headlessly from this host via
# the official google-colab-cli. The repo's first CLOUD recipe: no docker, no
# box you own — an ephemeral Colab VM rented in compute units from your Google
# plan. Everything credential-shaped stays on the host machine (the CLI's
# OAuth token cache / ADC / OAuth client config file); this repo holds
# commands and defaults, never secrets.
#
# WHAT YOU GET (and what it costs)
# --------------------------------
# Google AI Ultra 5x ($99.99/mo) bundles 2,000 Colab compute units/month
# (90-day rollover, consumed FIFO) plus $40/mo Google Cloud credits; AI Pro
# ($19.99) bundles 200 units; standalone Colab Pro+ ($49.99) 500 units.
# Community-measured burn rates (Flavio Copes, 2026-12; Google adjusts rates
# over time based on shape and cluster load):
#
#   GPU (Colab name)         VRAM     CU/hr       hours per 2,000 CU
#   T4                       16 GB    ~1.5-2.0    ~1,000-1,300
#   L4                       24 GB    ~3.0-4.8    ~415-665
#   G4 = RTX PRO 6000        96 GB    ~9-11       ~180-220   (default here)
#   A100                     40/80 GB ~10.5-15    ~130-190
#   H100                     80 GB    ~18         ~110
#
#   * MAX 24 HOURS per session. Paid tiers keep background execution alive
#     after you close the laptop — an idle VM keeps burning units until the
#     cap or until you run `down`. Stop it when you are done.
#   * /content is EPHEMERAL: a recycled VM re-downloads weights from HF.
#     --drive-cache keeps the HF cache on Google Drive across sessions
#     (slower I/O, but saves repeat multi-GB downloads).
#   * No hardware reservation: G4/H100 come from a shared dynamic pool. Peak
#     demand can fall back or refuse — a FAILED_PRECONDITION from `colab new`
#     is that, not a bug in this recipe.
#   * google-colab-cli 0.8.1 accepts T4/L4/G4/H100/A100 only. H200 appears in
#     some Colab UIs but is NOT in the CLI yet — this recipe passes unknown
#     --gpu values through with a loud warning (the CLI/API is authoritative;
#     it will not invent support). TPUs (v5e1/v6e1) exist but need a
#     different serving stack — out of scope here.
#
# FIT GUIDANCE (BF16 ≈ 2 bytes/param, plus KV cache headroom)
#   T4 16 GB: <=8B   | L4 24 GB: <=14B  | G4 96 GB: 27-32B BF16, ~70B quant
#   A100/H100 80 GB: ~27-32B BF16 (KV cache gets tight at long ctx)
#
# AUTH (host-side only — three routes, none of them in this repo)
#   1. default: the CLI's OAuth2 browser flow on first use; the token caches
#      host-side (OS keyring / ~/.config/colab-cli). First `up` prints a URL —
#      open it once in a browser to authorize.
#   2. ADC (headless): gcloud auth application-default login --scopes=openid,\
#      https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/\
#      auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
#      then export COLAB_AUTH=***
#   3. COLAB_OAUTH_CONFIG=/path/to/public-client.json (forwarded as `colab -c`).
#   SSH: the CLI's SSH bridge needs an ed25519 or ecdsa host key (it rejects
#   ssh-rsa) — `ssh-keygen -t ed25519` if you lack one, or point
#   COLAB_SSH_KEY at a suitable key.
#
# TERMS: Colab's ToS prohibits reselling API access or hosting public
# endpoints from these VMs, even on paid tiers. Private use only.
#
# PROVENANCE: the command sequence follows the official google-colab-cli
# README (v0.8.1, 2026-12) and the Colab v1beta API docs (runtimes.create /
# --proxy-mode bridge). NOT yet exercised against a live runtime at commit
# time — your first `up` is the verification, and `verify` is the gate.
#
# Usage:
#   ./deploy-colab.sh up                        # G4 + Qwen/Qwen3-32B default
#   ./deploy-colab.sh up --forward              # ... + SSH tunnel to :8000
#   ./deploy-colab.sh up --gpu H100 --ctx 65536
#   ./deploy-colab.sh up --gpu L4 --model Qwen/Qwen3-8B --dry-run
#   ./deploy-colab.sh status | verify | logs | diag | pool | down
#
# Env overrides: SESSION, GPU, MODEL, SERVED_NAME, PORT, MEMFRAC, CTX,
# MAX_SEQS, VLLM_SPEC, WAIT, FORWARD, HIGH_MEM, DRIVE_CACHE, COLAB_AUTH,
# COLAB_OAUTH_CONFIG, COLAB_SSH_KEY, LOGFILE
set -euo pipefail

SESSION="${SESSION:-colab-serve}"
GPU="${GPU:-G4}"
MODEL="${MODEL:-Qwen/Qwen3-32B}"
SERVED_NAME="${SERVED_NAME:-}"        # derived from MODEL after flag parsing
PORT="${PORT:-8000}"
MEMFRAC="${MEMFRAC:-0.90}"            # dedicated Colab VM, no desktop load
CTX="${CTX:-32768}"                   # conservative default; raise per VRAM
MAX_SEQS="${MAX_SEQS:-256}"
VLLM_SPEC="${VLLM_SPEC:-vllm}"        # pip/uv spec installed on the VM
WAIT="${WAIT:-1800}"                  # big-weight downloads + kernel compile
FORWARD="${FORWARD:-0}"               # open the local SSH tunnel on up
HIGH_MEM="${HIGH_MEM:-0}"             # colab new --high-mem (Pro/Pro+ tiers)
DRIVE_CACHE="${DRIVE_CACHE:-0}"       # persist the HF cache on Google Drive
LOGFILE="${LOGFILE:-/content/vllm-colab.log}"
KNOWN_GPUS="T4 L4 G4 H100 A100"       # google-colab-cli 0.8.1's list

VLLM_EXTRA=()                         # raw extra vllm serve args (--vllm-arg)
EXTRA_ENV=()                          # extra env for the remote server (--env)
DRY_RUN=0

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
usage() { awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$0"; }

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then usage; exit 0; fi
CMD="${1:-up}"
[[ $# -gt 0 ]] && shift || true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)         DRY_RUN=1 ;;
    --model)           MODEL="$2"; shift ;;
    --gpu)             GPU="$2"; shift ;;
    --name|--session)  SESSION="$2"; shift ;;
    --served-name)     SERVED_NAME="$2"; shift ;;
    --port)            PORT="$2"; shift ;;
    --ctx)             CTX="$2"; shift ;;
    --memfrac)         MEMFRAC="$2"; shift ;;
    --max-seqs)        MAX_SEQS="$2"; shift ;;
    --vllm)            VLLM_SPEC="$2"; shift ;;
    --vllm-arg)        VLLM_EXTRA+=("$2"); shift ;;
    --env)             EXTRA_ENV+=("$2"); shift ;;
    --wait)            WAIT="$2"; shift ;;
    --forward)         FORWARD=1 ;;
    --no-forward)      FORWARD=0 ;;
    --high-mem)        HIGH_MEM=1 ;;
    --drive-cache)     DRIVE_CACHE=1 ;;
    --ssh-key)         COLAB_SSH_KEY="$2"; shift ;;
    -h|--help)         usage; exit 0 ;;
    *) die "unknown flag: $1 (try --help)" ;;
  esac
  shift
done

# ---------- validation ----------
GPU="$(printf '%s' "$GPU" | tr '[:lower:]' '[:upper:]')"
[[ -n "$GPU" ]] || die "--gpu must not be empty (T4, L4, G4, H100, A100)"
[[ -n "$MODEL" ]] || die "MODEL is required (--model or MODEL env)"
[[ "$MODEL" != *"#"* ]] || die "MODEL must not contain '#'"
SERVED_NAME="${SERVED_NAME:-$(basename "$MODEL")}"
if ! echo " $KNOWN_GPUS " | grep -q " $GPU "; then
  log "WARN: '$GPU' is not in google-colab-cli 0.8.1's list ($KNOWN_GPUS). Passing it through — the CLI/API is authoritative (H200 is in some Colab UIs but not the CLI yet). If 'colab new' rejects it, that is the source of truth."
fi

# ---------- host-side plumbing (colab CLI + auth + ssh key) ----------
# COLAB_AUTH (oauth2|adc), COLAB_OAUTH_CONFIG (public client config path) and
# COLAB_SSH_KEY are ENVIRONMENT on the host — never repo content.
colab_base() {
  COLAB=(colab)
  [[ -n "${COLAB_AUTH:-}" ]] && COLAB+=(--auth "$COLAB_AUTH")
  [[ -n "${COLAB_OAUTH_CONFIG:-}" ]] && COLAB+=(-c "$COLAB_OAUTH_CONFIG")
  # Explicit return: the test line above is last and returns 1 when the env
  # vars are unset — set -e would kill the caller mid-up.
  return 0
}

# Portable timeout (macOS lacks coreutils' timeout): run_to SECS CMD...
run_to() {
  local secs="$1"; shift
  if command -v timeout >/dev/null 2>&1; then timeout "$secs" "$@"; else "$@"; fi
}

preflight() {
  command -v colab >/dev/null 2>&1 || die "google-colab-cli not found. Install: uv tool install google-colab-cli (or: pip install google-colab-cli). Linux/macOS only."
  command -v ssh >/dev/null 2>&1 || die "no ssh client on PATH — the colab CLI's exec/ssh bridge needs one"
  # The CLI sends a host pubkey (default: first of id_ed25519.pub/id_ecdsa.pub);
  # Colab's SSH endpoint rejects ssh-rsa.
  if [[ -n "${COLAB_SSH_KEY:-}" ]]; then
    [[ -f "$COLAB_SSH_KEY" || -f "$COLAB_SSH_KEY.pub" ]] || die "COLAB_SSH_KEY=$COLAB_SSH_KEY not found (key or .pub path)"
  elif ! ls ~/.ssh/id_ed25519.pub ~/.ssh/id_ecdsa.pub >/dev/null 2>&1; then
    die "no ed25519/ecdsa pubkey in ~/.ssh (Colab SSH rejects ssh-rsa). Generate one: ssh-keygen -t ed25519 — or point COLAB_SSH_KEY at a suitable key."
  fi
  check_auth
}

# A cheap authenticated probe. The first run prints an OAuth URL and waits for
# the browser flow; ADC users skip this entirely.
check_auth() {
  local out rc=0
  out=$(run_to 45 "${COLAB[@]}" sessions 2>&1) || rc=$?
  if [[ "$out" == *"authorize"* || "$out" == *"To authorize"* || "$out" == *"OAuth"* ]]; then
    die "colab CLI is not authenticated yet. One-time, host-side: run 'colab sessions' in a terminal and complete the browser sign-in it prints (token then caches host-side). Headless alternative: gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory and export COLAB_AUTH=*** Or export COLAB_OAUTH_CONFIG=/path/to/public-client.json."
  fi
  (( rc == 0 )) || die "colab sessions failed (rc=$rc): $out"
}

session_exists() {
  run_to 45 "${COLAB[@]}" sessions 2>/dev/null | grep -qw "$SESSION"
}

# ---------- remote command builders ----------
remote_serve_line() {
  local prefix="" kv
  for kv in "${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"}"; do prefix+="export $kv; "; done
  if (( DRIVE_CACHE )); then
    prefix+="export HF_HOME='/content/drive/MyDrive/hf-cache'; "
  fi
  local extra=""
  if (( ${#VLLM_EXTRA[@]} )); then
    extra=" $(printf '%s ' "${VLLM_EXTRA[@]}" | sed 's/ $//')"
  fi
  printf '%snohup vllm serve %s --served-model-name %s --host 127.0.0.1 --port %s --gpu-memory-utilization %s --max-model-len %s --max-num-seqs %s%s > %s 2>&1 < /dev/null &' \
    "$prefix" "$MODEL" "$SERVED_NAME" "$PORT" "$MEMFRAC" "$CTX" "$MAX_SEQS" "$extra" "$LOGFILE"
}

remote_health_cmd() { printf 'curl -sf -m 5 http://127.0.0.1:%s/health' "$PORT"; }

ssh_one() {  # run a remote shell line on the session, pass through output
  local ident=()
  [[ -n "${COLAB_SSH_KEY:-}" ]] && ident=(-i "$COLAB_SSH_KEY")
  run_to 300 "${COLAB[@]}" ssh -s "$SESSION" "${ident[@]+"${ident[@]}"}" -- "$1"
}

# ---------- local tunnel (the --forward path) ----------
TUNNEL_DIR="${TMPDIR:-/tmp}/localai-colab"
tunnel_pidfile() { printf '%s/tunnel-%s-%s.pid' "$TUNNEL_DIR" "$SESSION" "$PORT"; }
tunnel_logfile() { printf '%s/tunnel-%s-%s.log' "$TUNNEL_DIR" "$SESSION" "$PORT"; }

tunnel_alive() {
  local pf; pf="$(tunnel_pidfile)"
  [[ -f "$pf" ]] || return 1
  local pid; pid="$(cat "$pf" 2>/dev/null)" || return 1
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null || return 1
  curl -sf -m 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && return 0
  # health can lag a server restart; a live ssh process + listening port counts
  if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":${PORT}\$"; then
    return 0
  fi
  return 1
}

start_tunnel() {
  mkdir -p "$TUNNEL_DIR"
  if tunnel_alive; then
    log "tunnel already up on :${PORT} (pid $(cat "$(tunnel_pidfile)"))"
    return 0
  fi
  command -v colab >/dev/null 2>&1 || die "colab CLI missing — cannot build the ProxyCommand"
  local proxy; proxy="$(command -v colab) ssh --proxy-mode -s ${SESSION}"
  [[ -n "${COLAB_AUTH:-}" ]] && proxy+=" --auth ${COLAB_AUTH}"
  [[ -n "${COLAB_OAUTH_CONFIG:-}" ]] && proxy+=" -c ${COLAB_OAUTH_CONFIG}"
  [[ -n "${COLAB_SSH_KEY:-}" ]] && proxy+=" -i ${COLAB_SSH_KEY}"
  log "opening SSH tunnel :${PORT} -> runtime (ProxyCommand: colab ssh --proxy-mode)"
  nohup ssh -N \
    -o "ProxyCommand=${proxy}" \
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L "${PORT}:localhost:${PORT}" \
    root@colab-vm >>"$(tunnel_logfile)" 2>&1 &
  echo $! >"$(tunnel_pidfile)"
  local i
  for i in $(seq 1 30); do
    tunnel_alive && { log "tunnel up: http://127.0.0.1:${PORT}/v1"; return 0; }
    sleep 1
  done
  log "WARN: tunnel not healthy after 30s — check $(tunnel_logfile) (auth expired? no ed25519 key? session gone?)"
}

stop_tunnel() {
  local pf; pf="$(tunnel_pidfile)"
  if [[ -f "$pf" ]]; then
    local pid; pid="$(cat "$pf" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null && log "tunnel stopped (pid $pid)" || true
    rm -f "$pf"
  fi
}

# ---------- subcommands ----------
cmd_up() {
  colab_base
  local new_args=(new -s "$SESSION" --gpu "$GPU")
  (( HIGH_MEM )) && new_args+=(--high-mem)
  local serve_line; serve_line="$(remote_serve_line)"

  if (( DRY_RUN )); then
    cat <<EOF
# plan (nothing executed):
# 0. auth probe:        ${COLAB[*]} sessions
# 1. provision:         ${COLAB[*]} ${new_args[*]}          (skipped if session '$SESSION' exists)
# 2. install engine:    ${COLAB[*]} install -s ${SESSION} ${VLLM_SPEC}
# 3. launch (remote):   ${COLAB[*]} ssh -s ${SESSION} -- '<serve line>'
     ${serve_line}
# 4. readiness poll:    ${COLAB[*]} ssh -s ${SESSION} -- '$(remote_health_cmd)'   (up to ${WAIT}s)
EOF
    if (( DRIVE_CACHE )); then
      echo "# 3a. drive mount:      ${COLAB[*]} drivemount -s ${SESSION}   (HF cache persists across sessions)"
    fi
    if (( FORWARD )); then
      cat <<EOF
# 5. tunnel (local):    ssh -N -o "ProxyCommand=$(command -v colab 2>/dev/null || echo colab) ssh --proxy-mode -s ${SESSION}" \\
                         -o ExitOnForwardFailure=yes -L ${PORT}:localhost:${PORT} root@colab-vm
EOF
    fi
    cat <<EOF
# endpoint when up:     http://127.0.0.1:${PORT}/v1  (model '${SERVED_NAME}')
# teardown:             $0 down
EOF
    return 0
  fi

  preflight

  # balance check (best-effort; keeps the 2,000 CU/mo plan visible)
  local usage_out
  usage_out=$(run_to 45 "${COLAB[@]}" usage 2>&1) || true
  if [[ "$usage_out" =~ ([0-9]+(\.[0-9]+)?)\ *compute\ units ]]; then
    local bal="${BASH_REMATCH[1]}"
    log "compute units: ${bal} remaining — G4 burns ~9-11 CU/hr (~180-220 hr per 2,000 CU/mo)"
    if (( $(printf '%.0f' "$bal") < 50 )); then
      log "WARN: balance is low (${bal} CU). 'colab pay' manages the subscription."
    fi
  else
    log "WARN: could not read compute-unit balance from 'colab usage' — continuing"
  fi

  # 1. provision (idempotent: reuse an existing session of the same name)
  if session_exists; then
    log "session '$SESSION' already exists — reusing (note: it keeps whatever GPU it was created with; recreate it if you changed --gpu)"
  else
    log "provisioning session '$SESSION' on ${GPU} (this bills compute units the moment it is READY)"
    "${COLAB[@]}" "${new_args[@]}" || die "colab new failed — FAILED_PRECONDITION here usually means the ${GPU} pool is saturated at peak demand; retry later or pick another --gpu"
  fi

  # 2. engine install
  log "installing ${VLLM_SPEC} on the runtime (colab install)"
  "${COLAB[@]}" install -s "$SESSION" "$VLLM_SPEC" || die "colab install failed"
  if ! ssh_one 'command -v vllm >/dev/null 2>&1'; then
    log "vllm not on the ssh PATH after colab install — falling back to python3 -m pip"
    ssh_one "python3 -m pip install --quiet --upgrade ${VLLM_SPEC}" || die "pip install of ${VLLM_SPEC} failed on the runtime"
    ssh_one 'command -v vllm >/dev/null 2>&1' || die "vllm still not on PATH after pip install — run '$0 diag'"
  fi

  # 3. drive cache mount (before launch so HF_HOME exists at first download)
  if (( DRIVE_CACHE )); then
    log "mounting Google Drive for a persistent HF cache (first mount needs browser approval)"
    "${COLAB[@]}" drivemount -s "$SESSION" || die "colab drivemount failed"
  fi

  # 4. launch + readiness gate
  log "launching vLLM: model=$MODEL served='$SERVED_NAME' gpu=$GPU ctx=$CTX memfrac=$MEMFRAC port=$PORT"
  ssh_one "$serve_line" || die "failed to launch the server on the runtime — '$0 diag' for the picture"
  if (( WAIT > 0 )); then
    local t0=$SECONDS last_note=0
    log "waiting up to ${WAIT}s (first run downloads weights from HF; later runs on a recycled VM too unless --drive-cache)"
    while (( SECONDS - t0 < WAIT )); do
      if ssh_one "$(remote_health_cmd)" >/dev/null 2>&1; then
        log "server ready after $((SECONDS - t0))s"
        break
      fi
      if (( SECONDS - t0 - last_note >= 60 )); then
        last_note=$((SECONDS - t0))
        log "still starting (${last_note}s) — last log: $(ssh_one "tail -1 ${LOGFILE} 2>/dev/null" 2>/dev/null | tail -1 | tr -s ' ' | cut -c1-140 || echo '<empty>')"
      fi
      sleep 10
    done
    if ! ssh_one "$(remote_health_cmd)" >/dev/null 2>&1; then
      log "WARN: not ready after ${WAIT}s — last 60 log lines:"
      ssh_one "tail -60 ${LOGFILE}" 2>/dev/null || true
      log "run '$0 diag' for the full picture, or '$0 logs' to watch"
    fi
  fi

  # 5. optional local tunnel
  if (( FORWARD )); then
    start_tunnel
    log "endpoint: http://127.0.0.1:${PORT}/v1 (model '${SERVED_NAME}') — point OpenAI-compatible clients at it"
  else
    log "no tunnel opened (--forward to add one). Manual route: ssh -L ${PORT}:localhost:${PORT} -o 'ProxyCommand=$(command -v colab) ssh --proxy-mode -s ${SESSION}' root@colab-vm"
  fi
  log "REMINDER: the VM bills compute units until the 24h cap or '$0 down' — idle is not free"
}

cmd_down() {
  colab_base
  stop_tunnel
  if session_exists; then
    "${COLAB[@]}" stop -s "$SESSION" && log "session '$SESSION' stopped (billing halted)"
  else
    log "session '$SESSION' not present"
  fi
}

cmd_status() {
  colab_base
  if session_exists; then
    run_to 45 "${COLAB[@]}" status -s "$SESSION" 2>&1 || true
  else
    echo "session '$SESSION' not present"
  fi
  if tunnel_alive; then
    echo "tunnel: up on 127.0.0.1:${PORT} (pid $(cat "$(tunnel_pidfile)"))"
    printf 'GET /health    -> '; curl -s -m 5 -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:${PORT}/health" || echo "  (no response)"
    printf 'GET /v1/models -> '; curl -s -m 5 -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:${PORT}/v1/models" || echo "  (no response)"
  elif (( FORWARD )); then
    echo "tunnel: DOWN (log: $(tunnel_logfile))"
  else
    echo "tunnel: not opened (up --forward)"
  fi
  run_to 45 "${COLAB[@]}" usage 2>&1 | head -3 || true
}

cmd_logs() {
  colab_base
  session_exists || { echo "session '$SESSION' not present"; return 0; }
  ssh_one "tail -n ${1:-120} ${LOGFILE}" 2>/dev/null || echo "(no log at ${LOGFILE} yet — server may not have launched; '$0 diag')"
}

cmd_pool() {
  colab_base
  session_exists || { echo "session '$SESSION' not present"; return 0; }
  ssh_one "grep -aE 'GPU KV cache size|Maximum concurrency' ${LOGFILE} | tail -3" 2>/dev/null \
    || echo "(no KV-cache lines in ${LOGFILE} yet)"
}

cmd_diag() {
  colab_base
  echo "== session =="
  session_exists && run_to 45 "${COLAB[@]}" status -s "$SESSION" 2>&1 || echo "(session '$SESSION' not present)"
  echo
  echo "== compute units =="
  run_to 45 "${COLAB[@]}" usage 2>&1 | head -4 || true
  echo
  echo "== gpu on the runtime =="
  ssh_one 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader' 2>/dev/null || echo "(runtime unreachable or no GPU)"
  echo
  echo "== tunnel =="
  if tunnel_alive; then echo "up on 127.0.0.1:${PORT} (pid $(cat "$(tunnel_pidfile)"))"; else echo "down/not opened (log: $(tunnel_logfile 2>/dev/null))"; fi
  echo
  echo "== http (remote-side) =="
  printf 'GET /health    -> '; ssh_one "$(remote_health_cmd)" >/dev/null 2>&1 && echo "200" || echo "(no response)"
  printf 'GET /v1/models -> '; ssh_one "curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:${PORT}/v1/models" 2>/dev/null || echo "(no response)"
  echo
  echo "== last 40 lines =="
  ssh_one "tail -40 ${LOGFILE}" 2>/dev/null || echo "(no log at ${LOGFILE})"
}

cmd_verify() {
  # 4-stage gate: GPU on the runtime, served name, completion round-trip,
  # billing visibility. HTTP stages run over the tunnel when it is up, else
  # remote-side through the ssh bridge (noted in the output).
  colab_base
  session_exists || die "verify: session '$SESSION' not present — run '$0 up' first"

  printf 'stage 1/4 GPU on the runtime -> '
  local gpu_name
  gpu_name=$(ssh_one 'nvidia-smi --query-gpu=name --format=csv,noheader | head -1' 2>/dev/null) \
    || { echo "FAIL"; die "verify: nvidia-smi failed on the runtime"; }
  if [[ -n "$gpu_name" ]]; then echo "PASS ($gpu_name)"; else echo "FAIL"; die "verify: empty nvidia-smi output"; fi

  local http_base="" via_tunnel=0
  if tunnel_alive; then
    http_base="http://127.0.0.1:${PORT}"; via_tunnel=1
    echo "        (probing through the local tunnel)"
  else
    echo "        (no tunnel up — probing remote-side through the ssh bridge)"
  fi

  printf 'stage 2/4 GET /v1/models contains %s -> ' "$SERVED_NAME"
  local resp
  if (( via_tunnel )); then
    resp=$(curl -sS -m 10 "$http_base/v1/models" 2>/dev/null) || { echo "FAIL"; die "verify: /v1/models unreachable on :${PORT}"; }
  else
    resp=$(ssh_one "curl -sS -m 10 http://127.0.0.1:${PORT}/v1/models" 2>/dev/null) || { echo "FAIL"; die "verify: /v1/models unreachable remote-side"; }
  fi
  if [[ "$resp" == *"$SERVED_NAME"* ]]; then echo "PASS"; else echo "FAIL"; echo "$resp" | head -c 400; die "verify: served name not found"; fi

  printf 'stage 3/4 completion round-trip (temperature 0) -> '
  local body='{
    "model": "'"$SERVED_NAME"'",
    "messages": [{"role":"user","content":"How many primes are there below 100? Answer with the number only."}],
    "temperature": 0, "max_tokens": 64
  }'
  if (( via_tunnel )); then
    resp=$(curl -sS -m 300 "$http_base/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" 2>/dev/null) || { echo "FAIL"; die "verify: chat request failed"; }
  else
    resp=$(ssh_one "curl -sS -m 300 http://127.0.0.1:${PORT}/v1/chat/completions -H 'Content-Type: application/json' -d '$body'" 2>/dev/null) || { echo "FAIL"; die "verify: chat request failed"; }
  fi
  if echo "$resp" | python3 -c '
import json, sys
d = json.load(sys.stdin)
ok = bool((d["choices"][0]["message"].get("content") or "").strip())
sys.exit(0 if ok else 1)
' 2>/dev/null; then
    echo "PASS"
    echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("        answer:", (d["choices"][0]["message"].get("content") or "")[:120])' 2>/dev/null || true
  else
    echo "FAIL"; echo "$resp" | head -c 500; die "verify: empty completion"
  fi

  printf 'stage 4/4 billing visibility (colab usage) -> '
  local usage_out
  if usage_out=$(run_to 45 "${COLAB[@]}" usage 2>&1); then
    echo "PASS"
    echo "$usage_out" | head -3 | sed 's/^/        /'
  else
    echo "FAIL"; echo "$usage_out" | head -c 300
  fi
  log "verify complete — remember: 'down' halts billing; the 24h cap is not a stop button"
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