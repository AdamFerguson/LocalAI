#!/usr/bin/env python3
"""Test-only fake /v1/decisions server for tests/smoke-decision.sh.

Binds 127.0.0.1 port 0, prints the chosen port to stdout (one line, flushed),
then serves canned answers keyed on markers in the request:

  yes_no: yes=0.93 when the state contains "rm -rf" or the question contains
          "DESTRUCTIVE", else yes=0.04. "LOWMASS" anywhere in the question ->
          label_mass=0.15, else 0.9.
  choice: picks the option whose name appears in the state (case-insensitive),
          else the last option.
  score:  score=1.0.

Never leaves localhost. Not part of the shipped client — tests only.
"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/v1/decisions"):
            self.send_error(404, "not found")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            self.send_error(400, "bad request")
            return
        state = json.dumps(body.get("input", {}))
        answers = {}
        for q in body.get("questions", []):
            qid = q.get("id") or "q1"
            qtype = q.get("type")
            text = (q.get("question") or "") + " " + state
            if qtype == "yes_no":
                p = 0.93 if ("rm -rf" in state or "DESTRUCTIVE" in text) else 0.04
                mass = 0.15 if "LOWMASS" in text else 0.9
                answers[qid] = {"probabilities": {"yes": p, "no": round(1 - p, 4)},
                                "label_mass": mass}
            elif qtype == "choice":
                opts = [o["name"] if isinstance(o, dict) else str(o)
                        for o in q.get("options", [])]
                pick = next((o for o in opts if o.lower() in state.lower()),
                            opts[-1] if opts else "?")
                rest = 0.2 / max(1, len(opts) - 1) if len(opts) > 1 else 0.0
                probs = {o: (0.8 if o == pick else round(rest, 4)) for o in opts}
                answers[qid] = {"choice": pick, "probabilities": probs, "label_mass": 0.8}
            elif qtype == "score":
                answers[qid] = {"score": 1.0, "label_mass": 0.8}
        out = json.dumps({"model": body.get("model"), "answers": answers}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


if __name__ == "__main__":
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    print(srv.server_address[1], flush=True)
    srv.serve_forever()