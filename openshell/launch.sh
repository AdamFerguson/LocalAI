#!/usr/bin/env bash
# launch.sh — launch a harness inside an OpenShell sandbox.
#
# This is the only place that changes per harness. Everything else
# (install, gateway, image, providers) is per-machine and already done.
#
# Usage:
#   ./launch.sh claude                        # launch with ANTHROPIC_API_KEY
#   ./launch.sh codex                         # OpenAI Codex
#   ./launch.sh pi                            # Pi coding agent
#   ./launch.sh agy                           # Antigravity CLI (custom, unverified)
#   ./launch.sh claude --prompt "fix the bug"
#   ./launch.sh --upload pi                  # copy cwd into the sandbox first
#   ./launch.sh --dry-run claude              # print the command, no sandbox
#   ./launch.sh --name my-sandbox pi
#
# hermes is intentionally not launchable here — it runs under NemoClaw.
set -euo pipefail

IMAGE="${OPENSHELL_IMAGE:-harness-base:local}"
DRY_RUN=0
UPLOAD=0
NAME=""
HARNESS=""
FORWARD=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --upload) UPLOAD=1; shift ;;
    --name) NAME="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    -*) echo "launch.sh: unknown flag: $1" >&2; exit 2 ;;
    *)
      if [[ -z "$HARNESS" ]]; then HARNESS="$1"; shift
      else FORWARD+=("$1"); shift; fi ;;
  esac
done

if [[ -z "$HARNESS" ]]; then
  echo "launch.sh: usage: launch.sh [--upload] [--dry-run] [--name NAME] [--image IMAGE] <claude|codex|pi|agy> [args...]" >&2
  exit 2
fi

case "$HARNESS" in
  claude)  PROVIDER="anthropic";  COMMAND=(claude) ;;
  codex)   PROVIDER="openai";     COMMAND=(codex) ;;
  pi)      PROVIDER="openrouter"; COMMAND=(pi) ;;
  agy)     PROVIDER="google";     COMMAND=(agy) ;;
  hermes)
    echo "launch.sh: hermes runs under NemoClaw (nemohermes), not ad-hoc." >&2
    echo "See openshell/README.md for the NemoClaw path." >&2
    exit 2 ;;
  *)
    echo "launch.sh: unknown harness: $HARNESS (expected claude|codex|pi|agy)" >&2
    exit 2 ;;
esac

: "${NAME:=$(whoami)-$HARNESS-$(date +%s)}"

say() { printf '  %s\n' "$*"; }

echo "=== launch harness ==="
say "harness:  $HARNESS"
say "image:    $IMAGE"
say "provider: $PROVIDER"
say "name:     $NAME"
say "upload:   $([[ "$UPLOAD" == "1" ]] && echo 'cwd -> /workspace' || echo 'no (trailing command kept)')"
echo

if [[ "$UPLOAD" == "1" ]]; then
  UPLOAD_CMD=(openshell sandbox create --name "$NAME" --from "$IMAGE" --provider "$PROVIDER" --upload .:/workspace)
  say "--upload cannot be combined with a trailing command (per openshell)."
  say "step 1: ${UPLOAD_CMD[*]}"
  say "step 2: inside the sandbox shell, launch the harness:"
  say "        ${COMMAND[*]} ${FORWARD[*]:-}"
  if [[ "$DRY_RUN" != "1" ]]; then
    echo
    say "running step 1 now..."
    "${UPLOAD_CMD[@]}"
  fi
  exit 0
fi

CMD=(openshell sandbox create --name "$NAME" --from "$IMAGE" --provider "$PROVIDER" -- "${COMMAND[@]}" "${FORWARD[@]}")

if [[ "$DRY_RUN" == "1" ]]; then
  say "[dry-run] ${CMD[*]}"
  exit 0
fi

say "launching..."
"${CMD[@]}"
