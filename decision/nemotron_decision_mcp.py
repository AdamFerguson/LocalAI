#!/usr/bin/env python3
"""nemotron_decision_mcp.py — zero-dependency stdio MCP server for decision models.

Exposes one tool, `decide`, fronting an SGLang decision-model server
(/v1/decisions): state + typed question + options -> option probabilities.
Any MCP client can spawn it (pi: `pi mcp add`; Hermes: `mcp_servers:` in
config.yaml; Claude Code / Codex / agy: their MCP registration). Stdlib only.

Environment:
  NEMOTRON_DECISION_URL       server base URL (default http://127.0.0.1:30000)
  NEMOTRON_DECISION_MODEL     served model name (default nemotron-decision)
  NEMOTRON_DECISION_TIMEOUT   per-request HTTP timeout seconds (default 30)

Protocol: newline-delimited JSON-RPC 2.0 on stdin/stdout (the MCP stdio
transport). Implements initialize / tools/list / tools/call / ping and
empty resources+prompts lists. Nothing but JSON-RPC ever goes to stdout;
diagnostics go to stderr.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from decide import build_question, default_model, default_url, post_decisions  # noqa: E402

SERVER_INFO = {"name": "nemotron-decision", "version": "0.1.0"}

TOOL = {
    "name": "decide",
    "description": (
        "Ask a decision model (Nemotron 3.5 Decision) a bounded question about a state "
        "(text or JSON). Returns the probability of every option plus a confidence "
        "(label_mass) — no generated text. Types: yes_no, choice (options), score "
        "(ordered levels). Use for routing, triage, relevance, and safety-gate decisions; "
        "do NOT use for open-ended generation or chat."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "state": {
                "type": "string",
                "description": "The evidence: plain text, or a JSON object as a string.",
            },
            "question": {"type": "string", "description": "What to decide."},
            "type": {"type": "string", "enum": ["yes_no", "choice", "score"]},
            "options": {
                "type": "array",
                "items": {"type": "string"},
                "description": "For choice: 2-501 option labels, in input order.",
            },
            "levels": {
                "type": "array",
                "items": {"type": "string"},
                "description": "For score: 2-501 ordered rubric levels.",
            },
        },
        "required": ["state", "question", "type"],
    },
}


def _tool_decide(arguments: dict):
    qtype = arguments.get("type")
    question = arguments.get("question") or ""
    state = arguments.get("state")
    if isinstance(state, str):
        try:
            parsed = json.loads(state)
            state = parsed if isinstance(parsed, dict) else {"text": state}
        except json.JSONDecodeError:
            state = {"text": state}
    elif not isinstance(state, dict):
        raise ValueError("state must be a string or a JSON object")
    q = build_question(
        "q1", qtype, question,
        options=arguments.get("options"), levels=arguments.get("levels"),
    )
    timeout = float(os.environ.get("NEMOTRON_DECISION_TIMEOUT", "30"))
    resp = post_decisions(default_url(), default_model(), state, [q], timeout=timeout)
    return resp.get("answers") or resp


def _handle(msg: dict):
    """Return (result|None, is_error). None result => no response (notification)."""
    method = msg.get("method")
    params = msg.get("params") or {}
    if method == "initialize":
        return {
            "protocolVersion": params.get("protocolVersion") or "2025-06-18",
            "capabilities": {"tools": {}},
            "serverInfo": SERVER_INFO,
        }, False
    if method == "notifications/initialized":
        return None, False
    if method == "ping":
        return {}, False
    if method == "tools/list":
        return {"tools": [TOOL]}, False
    if method in ("resources/list", "prompts/list"):
        key = "resources" if method.startswith("resources") else "prompts"
        return {key: []}, False
    if method == "tools/call":
        name = params.get("name")
        if name != "decide":
            return {"content": [{"type": "text", "text": f"unknown tool: {name}"}],
                    "isError": True}, False
        try:
            answers = _tool_decide(params.get("arguments") or {})
            return {"content": [{"type": "text", "text": json.dumps(answers)}],
                    "isError": False}, False
        except Exception as e:  # tool-level errors are results, not protocol errors
            return {"content": [{"type": "text", "text": f"decide error: {e}"}],
                    "isError": True}, False
    if "id" in msg:
        return {"code": -32601, "message": f"method not found: {method}"}, True
    return None, False


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            print(f"mcp: skipping unparseable line: {line[:120]}", file=sys.stderr)
            continue
        if not isinstance(msg, dict):
            continue
        try:
            result, is_error = _handle(msg)
        except Exception as e:
            result, is_error = {"code": -32603, "message": f"internal: {e}"}, True
        if result is None:
            continue
        msg_id = msg.get("id")
        if is_error:
            envelope = {"jsonrpc": "2.0", "id": msg_id, "error": result}
        else:
            envelope = {"jsonrpc": "2.0", "id": msg_id, "result": result}
        sys.stdout.write(json.dumps(envelope) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())