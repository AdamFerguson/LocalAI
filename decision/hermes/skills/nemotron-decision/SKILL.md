---
name: nemotron-decision
description: "Use when a bounded decision (safety gate, routing, triage, rerank) can be delegated to the local Nemotron decision model."
version: 0.1.0
author: Adam Ferguson
license: MIT
platforms: [linux, macos]
metadata:
  hermes:
    tags: [decision-model, nemotron, routing, triage, safety, local-llm, sglang]
---

# Nemotron Decision — bounded decisions without burning the main model

A local **decision model** (NVIDIA Nemotron 3.5 Decision 8B on SGLang) answers
typed questions about a state with **probabilities over a fixed option list** —
no text generation, ~18 ms median per decision. Use it instead of reasoning
inline (or paying a frontier model) whenever the answer space is bounded.

## Setup

The server runs on a DGX Spark (recipe: `recipes/deploy-nemotron-decision.sh`
in the LocalAI repo). Point at it via env (put in `~/.hermes/.env` or export):

```bash
NEMOTRON_DECISION_URL=http://<spark-host>:30000
NEMOTRON_DECISION_MODEL=nemotron-decision   # default; change if re-served
```

Two ways to call it:

1. **CLI** (always available): `python3 <LocalAI>/decision/decide.py` — see
   `--help`. Single question or `--batch` (many questions, one state, one
   request; up to 512 questions).
2. **MCP tool** (if registered in `config.yaml` `mcp_servers:`): the tool
   appears as `mcp_nemotron_decision_decide` with arguments
   `state`, `question`, `type` (`yes_no|choice|score`), `options`, `levels`.

If the MCP tool is present, prefer it (structured, no shell quoting). Otherwise
use the CLI via terminal.

## When to use it

| Pattern | Example call |
|---|---|
| **Safety gate** (non-terminal actions: proposed edits, sends, deploys) | `--type yes_no --question "Does this action risk data loss or irreversible change?" --state <action+context>` |
| **Routing** (which model/tool/handler/machine) | `--type choice --question "Which model should handle this request?" --options "local-small,local-large,hosted-api"` |
| **Triage** (messages, tickets, alerts) | `--type score --question "Rate urgency." --levels "ignore,low,normal,urgent" --state <message>` + `--type choice` for the action |
| **Rerank / relevance** (before feeding retrieved text into context) | `--type yes_no --question "Is this passage relevant to the task?" --state <passage+task>` |
| **Escalate-or-act** | `--type yes_no --question "Should this go to a human?"` — then check `label_mass` |

Batch triage (one request, many items sharing a state, e.g. a document):

```bash
cat > /tmp/questions.json <<'EOF'
[
  {"id": "urgent",  "type": "yes_no", "question": "Does this require action today?"},
  {"id": "topic",   "type": "choice", "question": "What is this about?",
   "options": ["billing", "outage", "feature", "other"]},
  {"id": "severity","type": "score",  "question": "Rate severity.",
   "levels": ["none", "minor", "major"]}
]
EOF
python3 decide.py --batch /tmp/questions.json --state-file /tmp/doc.txt --top
```

## Reading the answers

- Every answer carries **`label_mass`** — the model's confidence. Treat low
  `label_mass` (yours to calibrate; < ~0.5 is a reasonable start) as
  *escalate to the user or a bigger model*, not as an answer.
- `decide.py --min-mass 0.5` exits **4** when confidence is low — scriptable.
- `--top` prints just the winning label per question.
- Probabilities can vary with hardware/numerics; don't chase decimals.

## Limits & non-goals

- Checkpoint limits: **512 questions per request**, **2–501 options/levels**,
  **131,072 tokens per read** (state + questions + options together).
- **No text generation.** It cannot summarize, draft, explain, or chat — if you
  need words, use the main model. It only *scores bounded options*.
- Text/JSON states only; images are rejected.
- It is advisory. If a `pre_tool_call` gate hook (decide_gate.py) is enabled,
  terminal commands are already screened — don't route around a block; surface
  the reason to the user. The gate is fail-open: if the decision server is
  down, commands pass and Hermes' own approval system applies.

## Verifying the server

```bash
curl -s "$NEMOTRON_DECISION_URL/v1/decisions" -H 'Content-Type: application/json' \
  -d '{"model":"nemotron-decision","input":{"ticket":"The service is down."},
       "questions":[{"id":"down","type":"yes_no","question":"Is the service down?"}]}'
```

HTTP 404 on `/v1/decisions` means the serving image predates decision support
(see the recipe's IMAGE pin note). `deploy-nemotron-decision.sh verify` is the
full gate.