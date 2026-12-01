#!/usr/bin/env bash
# install.sh — one-time OpenShell setup for a workstation (Mac mini, DGX Spark, pop-os).
#
# Wraps NVIDIA's upstream installer and adds the operator steps that are
# not in the upstream script:
#   macOS:   Docker Desktop grpc_endpoint fix (NVIDIA#3880 — supervisor
#            container can't reach the gateway from 127.0.0.1 otherwise)
#   Linux:   enable-linger so the user gateway survives logout (headless hosts)
#
# Idempotent. Nothing is written to disk without --write.
#
# Usage:
#   ./install.sh                 # check state, refuse to write
#   ./install.sh --write         # apply fixes, run upstream installer
#   ./install.sh --dry-run       # print what would happen, no changes
#
# No credentials, personal hosts, or paths — this file is safe to publish.
set -euo pipefail

DRY_RUN=0
WRITE=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --write) WRITE=1 ;;
    -h|--help)
      sed -n '2,17p' "$0"
      exit 0 ;;
    *)
      echo "install.sh: unknown flag: $arg" >&2
      echo "Run with -h for usage." >&2
      exit 2 ;;
  esac
done

OS_NAME="$(uname -s)"
ARCH="$(uname -m)"
ID_UN="$(id -un)"

echo "=== OpenShell install/verify ==="
echo "  OS:  $OS_NAME ($ARCH)"
echo

say() { printf '  %s\n' "$*"; }
run() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  [dry-run] $*"
    return 0
  fi
  "$@"
}

# --- upstream install ------------------------------------------------------
echo "■ OpenShell CLI + gateway"
if command -v openshell >/dev/null 2>&1; then
  if [[ "$DRY_RUN" != "1" ]]; then
    echo "  already installed; checking status"
    openshell status || true
  else
    say "openshell: already present (dry-run)"
  fi
else
  say "upstream installer: curl -LsSf https://raw.githubusercontent.com/ai-openshell/openshell/main/install.sh | sh"
  say "pin a release: OPENSHELL_VERSION=v0.1.11"
  if [[ "$WRITE" != "1" && "$DRY_RUN" != "1" ]]; then
    say "(not installing without --write)"
  fi
  if [[ "$DRY_RUN" != "1" && "$WRITE" == "1" ]]; then
    curl -LsSf https://raw.githubusercontent.com/ai-openshell/openshell/main/install.sh | sh
  fi
fi

# --- Docker / runtime ------------------------------------------------------
echo
echo "■ Container runtime (Docker >= 28.0 or Podman >= 5.x)"
if command -v docker >/dev/null 2>&1; then
  say "docker: $(docker version --format '{{.Server.Version}}' 2>/dev/null || echo 'present')"
elif command -v podman >/dev/null 2>&1; then
  say "podman: $(podman --version 2>/dev/null || echo 'present')"
else
  say "MISSING: install Docker (macOS: Docker Desktop; Linux: Docker Engine >= 28.0)"
  say "  macOS:  brew install --cask docker"
  say "  Linux:  see https://docs.github.com/en/installing-docker"
fi

# --- macOS Docker Desktop fix ----------------------------------------------
if [[ "$OS_NAME" == "Darwin" ]]; then
  echo
  echo "■ macOS: gateway grpc_endpoint (NVIDIA issue #3880)"
  GATEWAY_TOML="${HOME}/.config/openshell/gateway.toml"
  if [[ -f "$GATEWAY_TOML" ]] && grep -q 'host.docker.internal' "$GATEWAY_TOML"; then
    say "gateway.toml already has host.docker.internal — no change needed"
  else
    say "fix needed: supervisor container can't reach 127.0.0.1 under Docker Desktop."
    say "add to $GATEWAY_TOML:"
    say "  [openshell.drivers.docker]"
    say "  grpc_endpoint = \"https://host.docker.internal:17670\""
    say "then: brew services restart openshell"
    if [[ "$WRITE" == "1" && "$DRY_RUN" != "1" ]]; then
      mkdir -p "${HOME}/.config/openshell"
      if [[ ! -f "$GATEWAY_TOML" ]]; then
        cat > "$GATEWAY_TOML" <<'EOF'
[openshell.drivers.docker]
grpc_endpoint = "https://host.docker.internal:17670"
EOF
      else
        printf '\n[openshell.drivers.docker]\ngrpc_endpoint = "https://host.docker.internal:17670"\n' \
          >> "$GATEWAY_TOML"
      fi
      say "wrote $GATEWAY_TOML"
      say "now: brew services restart openshell"
    fi
  fi
fi

# --- Linux linger ----------------------------------------------------------
if [[ "$OS_NAME" == "Linux" ]]; then
  echo
  echo "■ Linux: enable-linger (so the user gateway survives logout)"
  if loginctl show-user "${ID_UN}" -p Linger 2>/dev/null | grep -q 'Linger=yes'; then
    say "linger already enabled"
  else
    say "run: sudo loginctl enable-linger ${ID_UN}"
    if [[ "$WRITE" == "1" && "$DRY_RUN" != "1" ]]; then
      sudo loginctl enable-linger "${ID_UN}"
      say "enabled linger for ${ID_UN}"
    fi
  fi
  echo
  echo "■ Linux: gateway service"
  say "  systemctl --user status openshell-gateway"
  say "  journalctl --user -u openshell-gateway -f"
fi

echo
echo "=== done ==="
echo "Next:"
echo "  bash openshell/build-image.sh     # build harness-base:local"
echo "  bash openshell/setup-providers.sh # import + create provider profiles"
echo "  bash openshell/launch.sh claude   # launch a harness (dry-run with --dry-run)"
