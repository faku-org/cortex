"""Servidor OpenAI-compatible minimo (#35): /v1/models y /v1/chat/completions con router falso."""

from common import check

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from serve_openai import State, build_prompt, make_handler


class FakeRouter:
    def run(self, prompt):
        return {
            "final": f"eco: {prompt}",
            "action": "answer",
            "final_action": "answer",
            "outcome": "answer",
            "confidence": 0.9,
            "not_found": False,
        }


check(
    build_prompt([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])
    == "S\n\nU",
    "build_prompt une system + user",
)
httpd = ThreadingHTTPServer(
    ("127.0.0.1", 0), make_handler(State(FakeRouter(), "cortex-test"))
)
port = httpd.server_address[1]
t = threading.Thread(target=httpd.serve_forever, daemon=True)
t.start()
try:
    models = json.loads(
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5).read()
    )
    check(models["data"][0]["id"] == "cortex-test", "/v1/models devuelve el modelo")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(
            {"model": "cortex-test", "messages": [{"role": "user", "content": "hola"}]}
        ).encode("utf-8"),
        headers={"content-type": "application/json"},
    )
    body = json.loads(urllib.request.urlopen(req, timeout=5).read())
    check(
        body["choices"][0]["message"]["content"] == "eco: hola",
        "chat/completions devuelve final",
    )
    check(body["usage"]["prompt_tokens"] > 0, "usage con tokens")
    check(body["cortex"]["action"] == "answer", "metadata cortex incluida")
finally:
    httpd.shutdown()
    httpd.server_close()
print("PASS test_serve_openai")
