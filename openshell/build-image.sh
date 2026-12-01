#!/usr/bin/env bash
# build-image.sh — build the shared, harness-agnostic agent image.
#
# One image with every supported harness installed, so any sandbox launched
# from it changes only the command after `--` and the policy, never the image.
#
# Supported in-image harnesses: claude code, codex, pi (all on Node).
# agy (Antigravity CLI) is not installed here — see the commented AGY layer in
# harnesses.Dockerfile — and hermes is deliberately not installed (use
# NemoClaw instead; see openshell/README.md).
#
# Usage:
#   ./build-image.sh                     # build with defaults
#   ./build-image.sh --dry-run           # print the build, no-op
#   ./build-image.sh --output localhost/h-base:v1
#   ./build-image.sh --image-tool podman
set -euo pipefail

OUTPUT="harness-base:local"
IMAGE_TOOL=""
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output) OUTPUT="$2"; shift 2 ;;
    --image-tool) IMAGE_TOOL="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "build-image.sh: unknown flag: $1" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DOCKERFILE="${SCRIPT_DIR}/harnesses.Dockerfile"

if command -v docker >/dev/null 2>&1; then
  IMAGE_TOOL="${IMAGE_TOOL:-docker}"
elif command -v podman >/dev/null 2>&1; then
  IMAGE_TOOL="${IMAGE_TOOL:-podman}"
elif [[ "$DRY_RUN" != "1" ]]; then
  echo "build-image.sh: neither docker nor podman found" >&2
  exit 1
else
  # Dry-run must not require a container engine: print the tool it would pick.
  IMAGE_TOOL="${IMAGE_TOOL:-docker}"
fi

# Local images must be in the local repository (podman) or a valid name (docker).
if [[ "$IMAGE_TOOL" == "podman" && "$OUTPUT" != localhost/* ]]; then
  OUTPUT="localhost/${OUTPUT}"
fi

say() { printf '  %s\n' "$*"; }

echo "=== build harness image ==="
say "tool:  $IMAGE_TOOL"
say "out:   $OUTPUT"
say "dockerfile: $DOCKERFILE"
say "PIN via env: CLAUDE_CODE_VERSION, CODEX_VERSION, PI_VERSION"
echo

if [[ "$DRY_RUN" == "1" ]]; then
  say "[dry-run] $IMAGE_TOOL build -t $OUTPUT -f $DOCKERFILE $SCRIPT_DIR"
  echo
  echo "Next:"
  echo "  $IMAGE_TOOL images | grep harness-base"
  echo "  openshell sandbox create --name smoke --from $OUTPUT -- claude --version"
  exit 0
fi

"$IMAGE_TOOL" build -t "$OUTPUT" -f "$DOCKERFILE" "$SCRIPT_DIR"

echo
say "built: $OUTPUT"
say "verify: openshell sandbox create --name smoke --from $OUTPUT -- claude --version"
