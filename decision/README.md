# decision/ — Nemotron Decision client & agent wiring

Client-side companion to `recipes/deploy-nemotron-decision.sh`: everything
needed to *use* a running decision server from your agents. Three pieces, all
**stdlib-only Python** (no pip installs, no daemons of their own):

| File | What it is |
|---|---|
| `decide.py` | CLI client for `/v1/decisions` — single or batch questions, probabilities + `label_mass` out, scriptable exit codes (`--min-mass` → 4 on low confidence). |
| `nemotron_decision_mcp.py` | Zero-dependency **stdio MCP server** exposing one `decide` tool. Register it with any MCP client (pi, Hermes, Claude Code, Codex, agy). |
| `hermes/decide_gate.py` | Hermes **`pre_tool_call` shell hook** — asks the decision model whether a proposed terminal command is risky; blocks (exit 2) above threshold; **fail-open** if the server is down. |
| `hermes/skills/nemotron-decision/` | Hermes **skill** teaching agents the bounded-decision patterns (gate / route / triage / rerank) and the confidence rules. |
| `hermes/config-snippet.yaml` | The `hooks:` / `mcp_servers:` blocks to merge into `~/.hermes/config.yaml`. |

Set the endpoint everywhere via env (or per-registration `env:`):

```bash
NEMOTRON_DECISION_URL=http://<spark-host>:30000   # recipe default port
NEMOTRON_DECISION_MODEL=nemotron-decision         # served-model-name
```

## Quick start — pi

pi speaks MCP natively (`~/.pi/agent/mcp.json`, same format as other clients):

```bash
pi mcp add nemotron-decision \
  --env NEMOTRON_DECISION_URL=http://<spark-host>:30000 -- \
  python3 /path/to/LocalAI/decision/nemotron_decision_mcp.py
pi mcp list
```

The tool appears as `mcp__nemotron-decision__decide`. Optional: a pi
**extension** (`~/.pi/agent/extensions/decide-gate.ts`) can intercept
`tool_call` events for a pi-native gate with `ctx.ui.confirm` prompts — pi's
docs list permission gates as a first-class extension use case; the MCP tool
plus the skill patterns cover the on-demand side without one.

## Quick start — Hermes

Three independent layers (see `hermes/config-snippet.yaml`):

1. **Safety gate** — copy `hermes/decide_gate.py` to
   `~/.hermes/agent-hooks/`, merge the `hooks:` block into
   `~/.hermes/config.yaml`, set `NEMOTRON_DECISION_URL`. First use prompts for
   consent; `hermes hooks test` validates. Runs in CLI, gateway, Desktop/TUI
   chat. Fail-open: server down ⇒ commands pass (Hermes' own approval system
   still applies).
2. **MCP tool** (optional) — merge the `mcp_servers:` block (needs `pip
   install mcp` in the Hermes env; restart after). Tool name:
   `mcp_nemotron_decision_decide`.
3. **Skill** — copy `hermes/skills/nemotron-decision/` into `~/.hermes/skills/`
   (or a profile's `skills/`) so agents load the patterns when a bounded
   decision comes up.

## Quick start — any harness via shell

`decide.py` is just a CLI — claude code, codex, agy, cron scripts, whatever:

```bash
python3 decide.py --type yes_no --question "Is this command destructive?" \
  --state "rm -rf /tmp/x" --top
# yes

python3 decide.py --type choice --question "Which team handles this?" \
  --options "billing,operations,security" --state-file ticket.json

python3 decide.py --batch questions.json --state-file doc.txt --top --min-mass 0.5
```

## Gate tuning

- `GATE_THRESHOLD` (default **0.7**) — block at P(risky) ≥ threshold. Start
  high (few false blocks), lower as you calibrate on your command mix.
- `GATE_TIMEOUT` (default 5 s) + hook `timeout: 10` — a hung decision server
  must never stall the agent; timeout ⇒ fail-open.
- The read-only skip list (ls/cat/git status/docker ps/…) is a **latency
  optimization, not a security boundary** — anything with shell metacharacters
  (`&&`, `;`, `|`, redirects, `$(`) is always asked about.
- The gate sees the command text (truncated to 6000 chars) and sends it to the
  decision server **on your LAN**. Don't put secrets in commands you expect
  gated; the server is yours, but treat the path like any other egress.

## Honest caveats

- Latency/throughput on GB10 is **not measured in this repo** (the ~18 ms
  figure is NVIDIA's RTX PRO 6000 number; the local.ai benchmark places the
  model on the Spark speed/accuracy frontier, but time it yourself:
  `time python3 decide.py ...`).
- Thresholds and skip lists are starting points, not calibrated values —
  calibrate on your own risky/safe command mix before trusting the gate.
- Option semantics for `choice` on a trained checkpoint: the cookbook confirms
  arbitrary options work, but labels come from the checkpoint's trained
  template — keep option names simple and single-purpose.
- `decide.py` exit codes: 0 ok · 2 transport/HTTP error · 3 usage error ·
  4 below `--min-mass`.