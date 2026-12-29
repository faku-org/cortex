"""Servidor OpenAI-compatible minimo para exponer un checkpoint/router de Cortex.

Pensado para correr desde el evaluador de WeGraph (`RESPONDER=local`):
  RESPONDER=local RESPONDER_MODEL=cortex-125m-v2-copy LOCAL_BASE_URL=http://127.0.0.1:8787/v1 bun run eval

Uso (desde la raiz):
  train/.venv/Scripts/python.exe train/serve_openai.py --ckpt runs/router-125m-v2-copy/ckpt/best.pt --port 8787

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (no-stream).
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from runtime import load_router
from sft_format import GEN_OUT, decode, encode


def build_prompt(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):  # contenido multimodal: concatenar textos
            c = "\n".join(
                p.get("text", "")
                for p in c
                if isinstance(p, dict) and p.get("type") == "text"
            )
        if c:
            parts.append(str(c))
    return "\n\n".join(parts).strip()


class State:
    def __init__(self, router, model_id: str):
        self.router = router
        self.model_id = model_id
        self.lock = threading.Lock()
        self.calls = 0


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, payload: dict):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("content-type", "application/json; charset=utf-8")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/health"):
                return self._send(200, {"ok": True, "model": state.model_id})
            if self.path.startswith("/v1/models"):
                return self._send(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": state.model_id,
                                "object": "model",
                                "owned_by": "cortex",
                            }
                        ],
                    },
                )
            self._send(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self._send(404, {"error": {"message": "not found"}})
            n = int(self.headers.get("content-length", "0") or 0)
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception as e:
                return self._send(400, {"error": {"message": f"json invalido: {e}"}})
            messages = req.get("messages") or []
            if not isinstance(messages, list) or not messages:
                return self._send(400, {"error": {"message": "messages requerido"}})
            prompt = build_prompt(messages)
            if not prompt:
                return self._send(400, {"error": {"message": "prompt vacio"}})
            t0 = time.time()
            with state.lock:
                out = state.router.run(prompt)
            state.calls += 1
            text = out.get("final")
            if not text:
                text = "No sé."
            usage = {
                "prompt_tokens": len(encode(prompt)),
                "completion_tokens": len(encode(text)),
                "total_tokens": len(encode(prompt)) + len(encode(text)),
            }
            cid = f"chatcmpl-cortex-{state.calls}"
            created = int(time.time())
            if req.get("stream"):
                # SSE minimo: un chunk con todo el texto, uno de cierre con usage y [DONE].
                self.send_response(200)
                self.send_header("content-type", "text/event-stream; charset=utf-8")
                self.send_header("cache-control", "no-cache")
                self.send_header("connection", "close")
                self.end_headers()

                def ev(obj):
                    self.wfile.write(
                        (
                            "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"
                        ).encode("utf-8")
                    )

                ev(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": text},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                ev(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": usage,
                    }
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True
                return
            self._send(
                200,
                {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": state.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": usage,
                    "cortex": {
                        "action": out.get("action"),
                        "final_action": out.get("final_action"),
                        "outcome": out.get("outcome"),
                        "confidence": out.get("confidence"),
                        "not_found": out.get("not_found"),
                        "seconds": round(time.time() - t0, 3),
                    },
                },
            )

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-id", help="default: nombre del run del checkpoint")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--graph", default=str(GEN_OUT / "graph.json"))
    ap.add_argument("--copy-constraint", action="store_true")
    ap.add_argument("--search-check", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    ckpt = Path(a.ckpt).resolve()
    model_id = a.model_id or ckpt.parent.parent.name
    router = load_router(
        ckpt,
        a.device,
        graph=json.loads(Path(a.graph).read_text(encoding="utf-8"))["nodes"],
        copy_constraint=a.copy_constraint,
        search_check=a.search_check,
    )
    state = State(router, model_id)
    httpd = ThreadingHTTPServer((a.host, a.port), make_handler(state))
    print(
        f"cortex openai-compatible en http://{a.host}:{a.port}/v1 model={model_id} device={a.device}",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
