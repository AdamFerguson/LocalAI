#!/bin/bash
# smoke-openshell.sh — hermetic checks for the openshell setup scripts.
#
# bash -n all scripts, then --dry-run assertions on launch/build/install.
# No openshell binary, no docker, no network.
set -euo pipefail

cd "$(dirname "$0")/.."
PASS=0
fail() { echo "FAIL: $*" >&2; exit 1; }

echo "── syntax"
for f in openshell/*.sh; do
  bash -n "$f" || fail "bash -n $f"
  echo "  ok: $f"
  PASS=$((PASS+1))
done

echo "── launch.sh dry-run"
for harness in claude codex pi agy; do
  out=$(bash openshell/launch.sh --dry-run "$harness")
  [[ "$out" == *"openshell sandbox create"* ]] || fail "launch.sh $harness: missing sandbox command"
  echo "  ok: launch.sh $harness"
  PASS=$((PASS+1))
done

out=$(bash openshell/launch.sh --dry-run --upload pi)
[[ "$out" == *"--upload"* ]] || fail "launch.sh --upload: missing upload step"
echo "  ok: launch.sh --upload"
PASS=$((PASS+1))

out=$(bash openshell/launch.sh --dry-run hermes 2>&1 || true)
[[ "$out" == *"NemoClaw"* ]] || fail "launch.sh hermes: expected NemoClaw guidance"
echo "  ok: launch.sh hermes guidance"
PASS=$((PASS+1))

out=$(bash openshell/launch.sh --dry-run --image custom/harness:dev claude)
[[ "$out" == *"custom/harness:dev"* ]] || fail "launch.sh --image: missing image"
echo "  ok: launch.sh --image"
PASS=$((PASS+1))

echo "── build-image.sh dry-run"
out=$(bash openshell/build-image.sh --dry-run)
[[ "$out" == *"tool:"* ]] || fail "build-image.sh: missing tool line"
[[ "$out" == *"harness-base:local"* ]] || fail "build-image.sh: missing default output"
echo "  ok: build-image.sh --dry-run"
PASS=$((PASS+1))

out=$(bash openshell/build-image.sh --dry-run --image-tool podman --output localhost/h-base:test1)
[[ "$out" == *"podman"* ]] || fail "build-image.sh --image-tool podman: missing tool"
[[ "$out" == *"localhost/h-base:test1"* ]] || fail "build-image.sh --output: missing output"
echo "  ok: build-image.sh --image-tool --output"
PASS=$((PASS+1))

echo "── setup-providers.sh dry-run"
out=$(bash openshell/setup-providers.sh --dry-run)
[[ "$out" == *"openshell profile lint"* ]] || fail "setup-providers.sh: missing lint step"
[[ "$out" == *"provider create"* ]] || fail "setup-providers.sh: missing create step"
echo "  ok: setup-providers.sh --dry-run"
PASS=$((PASS+1))

echo "── install.sh dry-run"
out=$(bash openshell/install.sh --dry-run)
[[ "$out" == *"upstream installer"* ]] || fail "install.sh: missing upstream step"
[[ "$out" == *"macOS"* || "$out" == *"Linux"* || "$out" == *"macOS"* ]] || \
  fail "install.sh: missing OS detection"
echo "  ok: install.sh --dry-run"
PASS=$((PASS+1))

echo
echo "smoke-openshell: $PASS checks passed"
