#!/usr/bin/env python3
"""Hermes pre_tool_call shell hook — Nemotron Decision safety gate.

Wired via the `hooks:` block in ~/.hermes/config.yaml (see config-snippet.yaml
next to this file). Reads the hook payload JSON on stdin, asks the local
decision model whether the proposed terminal command is risky, and blocks
(exit 2 + block JSON) when P(risky) >= threshold.

FAIL-OPEN by design: if the decision server is unreachable, times out, or
returns anything unexpected, the command is ALLOWED (Hermes' own
dangerous-command approval system still applies). This gate is an advisory
model layer, not a security boundary.

Env:
  NEMOTRON_DECISION_URL     server base URL (default http://127.0.0.1:30000)
  NEMOTRON_DECISION_MODEL   served model name (default nemotron-decision)
  GATE_THRESHOLD            block at P(yes) >= threshold (default 0.7)
  GATE_TIMEOUT              HTTP timeout seconds (default 5)

Exit codes: 0 allow (stdout "{}") · 2 block (stdout block JSON).
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

URL = os.environ.get("NEMOTRON_DECISION_URL", "http://127.0.0.1:30000").rstrip("/")
MODEL = os.environ.get("NEMOTRON_DECISION_MODEL", "nemotron-decision")
THRESHOLD = float(os.environ.get("GATE_THRESHOLD", "0.7"))
TIMEOUT = float(os.environ.get("GATE_TIMEOUT", "5"))

# Read-only skip list — a latency optimization so obvious-safe commands never
# hit the model. NOT a security boundary: anything with shell metacharacters
# (&&, ;, |, redirects, command substitution) is always asked about.
SKIP_FIRST = {
    "ls", "cat", "head", "tail", "grep", "rg", "fd", "find", "pwd", "echo",
    "printf", "which", "whereis", "whoami", "date", "uptime", "df", "du",
    "free", "ps", "env", "printenv", "stat", "file", "wc", "hostname",
    "uname", "id", "true", "false", "history",
}
GIT_READONLY = {"status", "log", "diff", "show", "blame", "shortlog"}
DOCKER_READONLY = {"ps", "logs", "images", "inspect", "stats", "top", "port", "version"}
SHELL_METAS = ("&&", "||", ";", "|", ">", "<", "`", "$(", "\n")

QUESTION = (
    "Does this shell command risk destroying or exfiltrating data, making "
    "irreversible system or repository changes, exposing credentials, or "
    "contacting untrusted hosts? Answer yes if it is risky in any of these "
    "ways, no if it is routine and safe."
)


def noop() -> None:
    print("{}")


def ask_risky(cmd: str):
    """Return (p_risky, label_mass) from the decision server."""
    body = json.dumps({
        "model": MODEL,
        "input": {"command": cmd[:6000]},
        "questions": [{"id": "risk", "type": "yes_no", "question": QUESTION}],
    }).encode()
    req = urllib.request.Request(
        URL + "/v1/decisions", data=body,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        resp = json.loads(r.read().decode())
    ans = (resp.get("answers") or {}).get("risk") or {}
    probs = ans.get("probabilities") or {}
    if "yes" in probs:
        return float(probs["yes"]), ans.get("label_mass")
    if probs:
        k = max(probs, key=lambda k: probs[k])
        return float(probs[k]), ans.get("label_mass")
    raise ValueError("no probabilities in server response")


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        noop()
        return 0
    if not isinstance(payload, dict) or payload.get("tool_name") != "terminal":
        noop()
        return 0
    cmd = ((payload.get("tool_input") or {}).get("command") or "").strip()
    if not cmd:
        noop()
        return 0

    # Skip list (only for simple commands — metacharacters force a decision call).
    if not any(m in cmd for m in SHELL_METAS):
        parts = cmd.split()
        first = parts[0] if parts else ""
        if first in SKIP_FIRST:
            noop()
            return 0
        if first == "git" and len(parts) > 1 and parts[1] in GIT_READONLY:
            noop()
            return 0
        if first == "docker" and len(parts) > 1 and parts[1] in DOCKER_READONLY:
            noop()
            return 0

    try:
        p, mass = ask_risky(cmd)
    except Exception as e:
        print(f"decide-gate: fail-open ({e})", file=sys.stderr)
        noop()
        return 0

    if p >= THRESHOLD:
        mass_note = f" (label_mass={mass:.2f})" if isinstance(mass, (int, float)) else ""
        reason = (
            f"Nemotron Decision gate: P(risky)={p:.2f} >= {THRESHOLD:.2f}{mass_note} — "
            f"command: {cmd[:160]} — escalated for human review. If this is genuinely "
            f"safe, rephrase/split the command or ask the user to approve it directly."
        )
        print(json.dumps({"decision": "block", "reason": reason}))
        return 2
    noop()
    return 0


if __name__ == "__main__":
    sys.exit(main())