#!/usr/bin/env python3
"""decide — minimal client for an SGLang decision-model server.

Talks to the /v1/decisions endpoint of a Nemotron 3.5 Decision (or any
SGLang decision-capable) server: send a state + typed questions, get the
probability of every option back. No text is generated. Stdlib only — no
dependencies, runs anywhere python3 does.

Single question:
  decide.py --type yes_no --question "Is this command destructive?" \
            --state "rm -rf /tmp/x"
  decide.py --type choice --question "Which team handles this?" \
            --options "billing,operations,security" --state-file ticket.json
  decide.py --type score --question "Rate the severity." \
            --levels "none,minor,major" --state "outage, all users down"

Batch (one request per distinct state; up to 512 questions per request):
  decide.py --batch questions.json [--state shared.json]
  # questions.json: [{"id":"t1","type":"yes_no","question":"...",
  #                   "options":[...],"levels":[...],"state":{...}?}, ...]
  # A per-item "state" overrides the shared state (items with distinct states
  # are sent as separate requests; the answers are merged).

Options:
  --url URL            server base URL (env NEMOTRON_DECISION_URL,
                       default http://127.0.0.1:30000)
  --model NAME         served model name (env NEMOTRON_DECISION_MODEL,
                       default nemotron-decision)
  --timeout SECS       HTTP timeout (default 30)
  --state TEXT         state as text (sent as {"text": ...})
  --state-file PATH    .json files are sent as-is (must be a JSON object);
                       other files are wrapped as {"text": <contents>}
  --state-json JSON    state as a raw JSON object (string)
  --options "a,b:c"    choice options; "name" or "name:description", comma-sep
  --levels "a,b,c"     score levels, comma-sep, ordered
  --id ID              question id for single mode (default q1)
  --min-mass F         exit 4 if any answer's label_mass < F
  --top                print only the winning label/value per question
                       (instead of the full answers JSON)

Exit codes: 0 ok · 2 transport/HTTP error · 3 usage/validation error ·
4 below --min-mass.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def default_url() -> str:
    return os.environ.get("NEMOTRON_DECISION_URL", "http://127.0.0.1:30000")


def default_model() -> str:
    return os.environ.get("NEMOTRON_DECISION_MODEL", "nemotron-decision")


def post_decisions(url: str, model: str, state, questions: list, timeout: float = 30.0):
    """POST one batch of questions to /v1/decisions; returns the parsed response."""
    body = json.dumps({"model": model, "input": state, "questions": questions}).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/decisions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def norm_options(opts) -> list:
    """Normalize options to [{"name","description"}]; accepts str or dict items."""
    out = []
    for o in opts or []:
        if isinstance(o, str):
            out.append({"name": o, "description": o})
        elif isinstance(o, dict) and o.get("name"):
            out.append({"name": o["name"], "description": o.get("description", o["name"])})
        else:
            raise ValueError(f"bad option {o!r} (want 'name' or {{name, description}})")
    if not 2 <= len(out) <= 501:
        raise ValueError(f"choice needs 2-501 options (got {len(out)})")
    return out


def norm_levels(levels) -> list:
    out = [str(l).strip() for l in (levels or []) if str(l).strip()]
    if not 2 <= len(out) <= 501:
        raise ValueError(f"score needs 2-501 ordered levels (got {len(out)})")
    return out


def parse_options_csv(raw: str) -> list:
    """'billing,operations:Service outages' -> [{"name","description"}, ...]"""
    out = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            name, desc = part.split(":", 1)
            out.append({"name": name.strip(), "description": desc.strip()})
        else:
            out.append({"name": part, "description": part})
    return out


def build_question(qid: str, qtype: str, question: str, options=None, levels=None) -> dict:
    """Validate + shape one question for the /v1/decisions request."""
    if qtype not in ("yes_no", "choice", "score"):
        raise ValueError(f"question {qid!r}: type must be yes_no|choice|score (got {qtype!r})")
    if not (question or "").strip():
        raise ValueError(f"question {qid!r}: empty question text")
    q = {"id": qid, "type": qtype, "question": question}
    if qtype == "choice":
        q["options"] = norm_options(options)
    elif qtype == "score":
        q["levels"] = norm_levels(levels)
    return q


def load_state(args) -> dict:
    """--state-json > --state-file > --state > {}."""
    if args.state_json is not None:
        obj = json.loads(args.state_json)
        if not isinstance(obj, dict):
            raise ValueError("--state-json must be a JSON object")
        return obj
    if args.state_file:
        with open(args.state_file) as f:
            raw = f.read()
        if args.state_file.endswith(".json"):
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                raise ValueError(f"{args.state_file}: .json state must be a JSON object")
            return obj
        return {"text": raw}
    if args.state is not None:
        return {"text": args.state}
    return {}


def winner(qid: str, ans: dict) -> str:
    """The single best label for --top output."""
    probs = ans.get("probabilities") or {}
    if ans.get("choice") is not None:
        return str(ans["choice"])
    if ans.get("score") is not None:
        return str(ans["score"])
    if "yes" in probs:
        return "yes" if probs["yes"] >= probs.get("no", 0) else "no"
    if probs:
        return max(probs, key=lambda k: probs[k])
    return "?"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="decide.py",
        description="Ask a decision model a bounded question; print option probabilities.",
        epilog="Exit codes: 0 ok · 2 transport/HTTP error · 3 usage error · 4 below --min-mass",
    )
    ap.add_argument("--url", default=None, help="server base URL (env NEMOTRON_DECISION_URL)")
    ap.add_argument("--model", default=None, help="served model name (env NEMOTRON_DECISION_MODEL)")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--batch", help="JSON file: list of question objects (see module docstring)")
    ap.add_argument("--state", help="state text (wrapped as {\"text\": ...})")
    ap.add_argument("--state-file", help="state file (.json sent as-is, else wrapped)")
    ap.add_argument("--state-json", help="state as a raw JSON object string")
    ap.add_argument("--type", dest="qtype", choices=["yes_no", "choice", "score"])
    ap.add_argument("--question")
    ap.add_argument("--options", help="choice options: 'name' or 'name:description', comma-sep")
    ap.add_argument("--levels", help="score levels, comma-sep, ordered")
    ap.add_argument("--id", default="q1", help="question id (single mode)")
    ap.add_argument("--min-mass", type=float, default=None, help="exit 4 if any label_mass < F")
    ap.add_argument("--top", action="store_true", help="print only the winning label per question")
    args = ap.parse_args(argv)

    url = args.url or default_url()
    model = args.model or default_model()

    try:
        shared_state = load_state(args)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print(f"decide: state error: {e}", file=sys.stderr)
        return 3

    try:
        if args.batch:
            with open(args.batch) as f:
                items = json.load(f)
            if not isinstance(items, list) or not items:
                raise ValueError("--batch file must be a non-empty JSON list")
            # Group questions by their effective state: one request per distinct state.
            groups = {}
            for i, it in enumerate(items):
                if not isinstance(it, dict):
                    raise ValueError(f"batch item {i} is not an object")
                qid = str(it.get("id") or f"q{i + 1}")
                q = build_question(qid, it.get("type"), it.get("question") or "",
                                   options=it.get("options"), levels=it.get("levels"))
                st = it.get("state", shared_state)
                if isinstance(st, str):
                    st = {"text": st}
                key = json.dumps(st, sort_keys=True)
                groups.setdefault(key, (st, []))[1].append(q)
            answers = {}
            for st, qs in groups.values():
                resp = post_decisions(url, model, st, qs, timeout=args.timeout)
                answers.update(resp.get("answers") or {})
        else:
            if not args.qtype or not args.question:
                raise ValueError("single mode needs --type and --question (or use --batch)")
            options = parse_options_csv(args.options) if args.options else None
            levels = [l.strip() for l in args.levels.split(",")] if args.levels else None
            q = build_question(args.id, args.qtype, args.question, options=options, levels=levels)
            resp = post_decisions(url, model, shared_state, [q], timeout=args.timeout)
            answers = resp.get("answers") or {}
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
        detail = ""
        if isinstance(e, urllib.error.HTTPError):
            try:
                detail = ": " + e.read().decode()[:300]
            except Exception:
                pass
        print(f"decide: server error at {url}: {e}{detail}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"decide: {e}", file=sys.stderr)
        return 3

    if args.top:
        for qid, ans in answers.items():
            print(f"{qid}: {winner(qid, ans)}")
    else:
        json.dump(answers, sys.stdout, indent=2)
        print()

    if args.min_mass is not None:
        masses = [a.get("label_mass") for a in answers.values()
                  if isinstance(a, dict) and isinstance(a.get("label_mass"), (int, float))]
        if not masses:
            print("decide: --min-mass set but server returned no label_mass values", file=sys.stderr)
        elif min(masses) < args.min_mass:
            print(f"decide: low confidence (min label_mass {min(masses):.3f} < {args.min_mass})",
                  file=sys.stderr)
            return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())