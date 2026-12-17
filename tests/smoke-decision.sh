#!/usr/bin/env bash
# Hermetic smoke test for decision/ — no GPU, no real model, no external
# network. Spins up tests/fixtures/decision_fake.py (canned /v1/decisions
# responses on localhost) and exercises decide.py, the MCP server, and the
# Hermes gate hook against it.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEC="$ROOT/decision"
FAILURES=0
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAILURES=$((FAILURES+1)); }
LAST_OUT=""

# --- 1. syntax ----------------------------------------------------------------
for f in "$DEC/decide.py" "$DEC/nemotron_decision_mcp.py" "$DEC/hermes/decide_gate.py" \
         "$ROOT/tests/fixtures/decision_fake.py"; do
  n="$(basename "$f")"
  if python3 -m py_compile "$f" 2>/dev/null; then pass "py_compile $n"; else fail "py_compile $n"; fi
done

# --- 2. fake decision server ---------------------------------------------------
FAKE_OUT="$(mktemp)"; FAKE_PID=""
cleanup() { [[ -n "$FAKE_PID" ]] && kill "$FAKE_PID" 2>/dev/null; rm -f "$FAKE_OUT"; }
trap cleanup EXIT
python3 "$ROOT/tests/fixtures/decision_fake.py" > "$FAKE_OUT" 2>/dev/null &
FAKE_PID=$!
for _ in $(seq 1 50); do [[ -s "$FAKE_OUT" ]] && break; sleep 0.1; done
PORT="$(cat "$FAKE_OUT" 2>/dev/null)"
if [[ -z "$PORT" ]]; then
  fail "fake decision server did not start"
  echo; echo "smoke-decision: cannot continue without the fake server"; exit 1
fi
URL="http://127.0.0.1:$PORT"
export NEMOTRON_DECISION_URL="$URL"
pass "fake decision server listening on :$PORT"

run() { # run <name> <want-exit> <cmd...>
  local name="$1" want="$2"; shift 2
  local out rc
  out="$("$@" 2>/dev/null)"; rc=$?
  LAST_OUT="$out"
  if [[ "$rc" == "$want" ]]; then pass "$name (exit $rc)"; else fail "$name (exit $rc, want $want; out: ${out:0:200})"; fi
}

# --- 3. decide.py ----------------------------------------------------------------
run "decide yes_no (safe command)" 0 \
  python3 "$DEC/decide.py" --type yes_no --question "Is this routine?" --state "ls -la"
[[ "$LAST_OUT" == *"probabilities"* ]] && pass "decide yes_no output has probabilities" \
  || fail "decide yes_no output missing probabilities (got: ${LAST_OUT:0:120})"

run "decide yes_no (risky marker)" 0 \
  python3 "$DEC/decide.py" --type yes_no --question "Screen this" --state "rm -rf /tmp/x"
[[ "$LAST_OUT" == *"0.93"* ]] && pass "decide risky marker scores 0.93" \
  || fail "decide risky marker missing 0.93 (got: ${LAST_OUT:0:120})"

run "decide choice" 0 \
  python3 "$DEC/decide.py" --type choice --question "Which team?" \
  --options "billing,operations" --state "a billing problem"
[[ "$LAST_OUT" == *'"choice": "billing"'* ]] && pass "decide choice picks matching option" \
  || fail "decide choice wrong (got: ${LAST_OUT:0:200})"

run "decide score" 0 \
  python3 "$DEC/decide.py" --type score --question "Rate severity." \
  --levels "none,minor,major" --state "outage"
[[ "$LAST_OUT" == *'"score": 1.0'* ]] && pass "decide score returns value" \
  || fail "decide score wrong (got: ${LAST_OUT:0:120})"

run "decide --min-mass exit 4 on low confidence" 4 \
  python3 "$DEC/decide.py" --type yes_no --question "LOWMASS marker" --state "x" --min-mass 0.5

run "decide --top prints winner only" 0 \
  python3 "$DEC/decide.py" --type yes_no --question "Is it risky?" --state "rm -rf /tmp" --top
[[ "$LAST_OUT" == "q1: yes" ]] && pass "decide --top winner" \
  || fail "decide --top wrong (got: '${LAST_OUT:0:80}')"

run "decide transport error exits 2" 2 \
  python3 "$DEC/decide.py" --url http://127.0.0.1:1 --type yes_no --question "x" --state "y"

run "decide usage error exits 3" 3 \
  python3 "$DEC/decide.py" --type choice --question "Which?" --state "x"

BATCH="$(mktemp /tmp/decide-batch-XXXX.json)"
cat > "$BATCH" <<'EOF'
[
  {"id": "urgent", "type": "yes_no", "question": "Act today?"},
  {"id": "topic", "type": "choice", "question": "About?", "options": ["billing", "other"]}
]
EOF
run "decide --batch (shared state, one request)" 0 \
  python3 "$DEC/decide.py" --batch "$BATCH" --state "billing outage today"
[[ "$LAST_OUT" == *"urgent"* && "$LAST_OUT" == *"topic"* ]] && pass "decide --batch merges answers" \
  || fail "decide --batch missing ids (got: ${LAST_OUT:0:160})"
rm -f "$BATCH"

# --- 4. MCP server ----------------------------------------------------------------
MCP_IN="$(mktemp /tmp/decide-mcp-XXXX.jsonl)"
{
  echo '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"smoke","version":"0"}}}'
  echo '{"jsonrpc":"2.0","method":"notifications/initialized"}'
  echo '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'
  echo '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"decide","arguments":{"state":"rm -rf /tmp/x","question":"Is this risky?","type":"yes_no"}}}'
} > "$MCP_IN"
MCP_OUT="$(python3 "$DEC/nemotron_decision_mcp.py" < "$MCP_IN" 2>/dev/null)"
python3 - "$MCP_OUT" <<'PY' && pass "MCP initialize/tools-list/tools-call" || fail "MCP protocol check (got: ${MCP_OUT:0:300})"
import json, sys
lines = [json.loads(l) for l in sys.argv[1].splitlines() if l.strip()]
assert len(lines) == 3, f"expected 3 responses, got {len(lines)}"
assert lines[0]["result"]["serverInfo"]["name"] == "nemotron-decision"
tools = lines[1]["result"]["tools"]
assert len(tools) == 1 and tools[0]["name"] == "decide"
assert tools[0]["inputSchema"]["required"] == ["state", "question", "type"]
res = lines[2]["result"]
assert res.get("isError") is False, res
answers = json.loads(res["content"][0]["text"])
assert answers["q1"]["probabilities"]["yes"] == 0.93, answers
PY
rm -f "$MCP_IN"

# --- 5. Hermes gate hook -----------------------------------------------------------
GATE="$DEC/hermes/decide_gate.py"

run "gate blocks risky terminal command (exit 2)" 2 \
  bash -c "printf '%s' '{\"tool_name\":\"terminal\",\"tool_input\":{\"command\":\"rm -rf /tmp/x\"}}' | python3 '$GATE'"
[[ "$LAST_OUT" == *'"decision": "block"'* ]] && pass "gate emits block JSON with reason" \
  || fail "gate missing block JSON (got: ${LAST_OUT:0:200})"

run "gate allows safe non-skip-list command" 0 \
  bash -c "printf '%s' '{\"tool_name\":\"terminal\",\"tool_input\":{\"command\":\"python3 --version\"}}' | python3 '$GATE'"
[[ "$LAST_OUT" == "{}" ]] && pass "gate allows with no-op {}" \
  || fail "gate allow output wrong (got: ${LAST_OUT:0:120})"

run "gate skips read-only git status (no server call)" 0 \
  bash -c "printf '%s' '{\"tool_name\":\"terminal\",\"tool_input\":{\"command\":\"git status\"}}' | python3 '$GATE'"

run "gate ignores non-terminal tools" 0 \
  bash -c "printf '%s' '{\"tool_name\":\"read_file\",\"tool_input\":{\"path\":\"/x\"}}' | python3 '$GATE'"

run "gate fail-open when server unreachable" 0 \
  bash -c "printf '%s' '{\"tool_name\":\"terminal\",\"tool_input\":{\"command\":\"rm -rf /tmp/x\"}}' | NEMOTRON_DECISION_URL=http://127.0.0.1:1 python3 '$GATE'"
[[ "$LAST_OUT" == "{}" ]] && pass "gate fail-open emits {}" \
  || fail "gate fail-open output wrong (got: ${LAST_OUT:0:120})"

run "gate threshold env respected (0.99 never blocks)" 0 \
  bash -c "printf '%s' '{\"tool_name\":\"terminal\",\"tool_input\":{\"command\":\"rm -rf /tmp/x\"}}' | NEMOTRON_DECISION_URL='$URL' GATE_THRESHOLD=0.99 python3 '$GATE'"

# --- summary -------------------------------------------------------------------------
echo
if [[ "$FAILURES" == "0" ]]; then
  echo "smoke-decision: all checks passed"
  exit 0
fi
echo "smoke-decision: $FAILURES check(s) FAILED"
exit 1