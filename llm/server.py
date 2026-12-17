"""Optional LLM service. Only the `llm` profile starts this; core runs rule-only."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

from llm.parser import make_parser

PARSER = make_parser("qwen" if os.environ.get("RCL_LLM", "") == "qwen" else "rule")


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        if self.path != "/parse":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        delta = PARSER.parse(
            body.get("text", ""),
            user_id=body.get("user_id", "anon"),
            version=body.get("version", "delta-0001"),
        )
        payload = json.dumps(delta.as_dict(), ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # silence
        return


if __name__ == "__main__":
    port = int(os.environ.get("RCL_LLM_PORT", "8077"))
    print(f"llm parser ({PARSER.name}) listening on :{port}")
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()
