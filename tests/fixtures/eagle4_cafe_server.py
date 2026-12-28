"""Synthetic cafe-llama.cpp CLI/HTTP contract only; no weights or inference."""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
if "--help" in args:
    print("--spec-type none,draft-eagle4 --model-draft --offline --slots --api-key "
          "--alias --spec-draft-n-max --spec-draft-p-min")
    sys.exit()


def flag(key):
    return args[args.index(key) + 1]


assert flag("--host") == "127.0.0.1" and flag("--spec-type") == "draft-eagle4"
assert "--offline" in args and flag("-np") == "1" and "LLAMA_ARG_SPEC_TYPE" not in os.environ


class Handler(BaseHTTPRequestHandler):
    def authorized(self):
        if self.headers.get("Authorization") == "Bearer " + os.environ["LLAMA_API_KEY"]:
            return True
        self.send_error(401)
        return False

    def reply(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.authorized():
            return
        mode = os.environ["TEST_E4_CAFE_CASE"]
        self.reply({
            "/health": {"status": "ok"},
            "/props": {"model_path": flag("-m"),
                       "model_alias": flag("--alias") if mode != "wrong_owner" else "foreign",
                       "total_slots": 1},
            "/slots": [{"id": 0, "speculative": mode != "no_draft", "n_ctx": int(flag("-c"))}],
        }[self.path])

    def do_POST(self):
        if not self.authorized():
            return
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self.reply({"tokens": [10, 20]})
            return
        assert self.path == "/completion" and payload["stream"] and payload["prompt"] == "fixture request"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        item = {"content": "fixture", "stop": True, "tokens_evaluated": 2, "tokens_predicted": 1,
                "timings": {"draft_n": 2, "draft_n_accepted": 1}}
        self.wfile.write(("data: " + json.dumps(item) + "\n\n").encode())

    def log_message(self, *_):
        pass


HTTPServer(("127.0.0.1", int(flag("--port"))), Handler).serve_forever()
