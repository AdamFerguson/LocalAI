#!/usr/bin/env bash
# setup-providers.sh — one-time provider profiles for the supported harnesses.
#
# Imports each profile in openshell/providers/ and creates the provider.
# Credentials are read from the environment (or the keychain the agent uses),
# never from a file. Use --dry-run to print the steps without touching anything.
#
# Usage:
#   ./setup-providers.sh                    # create anthropic + openai + openrouter
#   ./setup-providers.sh --dry-run
#   ./setup-providers.sh --providers anthropic,openai
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROVIDERS="anthropic,openai,openrouter"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --providers) PROVIDERS="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "setup-providers.sh: unknown flag: $1" >&2; exit 2 ;;
  esac
done

# (profile file, provider name, expected env var)
declare -A PROFILE_FILE
PROFILE_FILE[anthropic]="${SCRIPT_DIR}/providers/anthropic.yaml"
PROFILE_FILE[openai]="${SCRIPT_DIR}/providers/openai.yaml"
PROFILE_FILE[openrouter]="${SCRIPT_DIR}/providers/openrouter.yaml"
# google (agy) and hermes are intentionally not created by this script —
# agy has no official provider profile (custom, unverified) and hermes runs
# under NemoClaw. See openshell/README.md.
declare -A ENV_VAR
ENV_VAR[anthropic]="ANTHROPIC_API_KEY"
ENV_VAR[openai]="OPENAI_API_KEY"
ENV_VAR[openrouter]="OPENROUTER_API_KEY"

# verify profile lints + provider create --dry-run output
if [[ "$DRY_RUN" != "1" ]]; then
  command -v openshell >/dev/null 2>&1 || {
    echo "setup-providers.sh: openshell not found — run openshell/install.sh first" >&2
    exit 1
  }
fi

say() { printf '  %s\n' "$*"; }

for p in ${PROVIDERS//,/ }; do
  file="${PROFILE_FILE[$p]:-}"
  env_var="${ENV_VAR[$p]:-}"
  if [[ -z "$file" ]]; then
    say "skip $p (no profile in this repo)"
    continue
  fi

  echo "■ $p"
  say "profile file: $file"

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  [dry-run] openshell profile lint -f $file"
    echo "  [dry-run] openshell profile import -f $file"
    echo "  [dry-run] ${env_var}=\${${env_var}} openshell provider create --name $p --type $p --from-existing"
    continue
  fi

  if ! openshell profile lint -f "$file"; then
    echo "setup-providers.sh: profile $p failed lint — fix the YAML before importing" >&2
    exit 1
  fi

  openshell profile import -f "$file"

  if [[ -z "${!env_var:-}" ]]; then
    echo "setup-providers.sh: $env_var is not set — cannot create provider '$p'." >&2
    echo "  Set it in your shell, then re-run this script:" >&2
    echo "  $env_var=... ./setup-providers.sh --providers $p --dry-run" >&2
    exit 1
  fi

  # --from-existing reads the key from the environment; the value is stored
  # by the gateway, never echoed. Make sure it is in the process environment.
  export "$env_var"
  openshell provider create --name "$p" --type "$p" --from-existing
  say "created provider '$p' (key read from $env_var)"
done

echo
echo "=== done ==="
echo "Providers are per-machine state. The gateway injects the key only at approved"
echo "endpoints; agents never see the raw credential."
