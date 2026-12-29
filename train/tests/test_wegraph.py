"""Retrieval WeGraph real por MCP (`/mcp`: search_graph + get_node): cliente, Router y eval (servidor fake local)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from common import check

import torch

from actions import ACTION_TOKENS, END_ID, RESULT_ID, SPECIAL_IDS
from eval_router import evaluate
from runtime import Router
from sft_format import encode
from wegraph import (
    WeGraphClient,
    WeGraphError,
    WeGraphRetriever,
    make_retriever,
    nodes_from_result,
)

FIXTURE = (
    Path(__file__).resolve().parent.parent.parent
    / "data-gen"
    / "fixtures"
    / "graph.json"
)
GRAPH = json.loads(FIXTURE.read_text(encoding="utf-8"))["nodes"]
BY_ID = {n["id"]: n for n in GRAPH}
TOKEN = "test-token"


def _tokens(s: str) -> set[str]:
    import unicodedata

    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return set(__import__("re").findall(r"[a-z0-9]+", s))


class Handler(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("content-length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        Handler.seen.append(
            {"path": self.path, "auth": self.headers.get("authorization"), "body": body}
        )
        if self.path != "/mcp":
            return self._send(404, {"error": {"code": "NOT_FOUND", "message": "path"}})
        if self.headers.get("authorization") != f"Bearer {TOKEN}":
            return self._send(
                401,
                {
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "error": {"code": -32001, "message": "token"},
                },
            )
        params = body.get("params") or {}
        name, args = params.get("name"), params.get("arguments") or {}
        if name == "search_graph":
            q = args.get("query", "")
            k = int(args.get("limit", 20))
            qs = _tokens(q)
            scored = []
            for i, nd in enumerate(GRAPH):
                words = _tokens(
                    f"{nd['label']} {nd['content']} {' '.join(nd.get('tags', []))}"
                )
                score = len(qs & words)
                if score > 0:
                    scored.append((score, -i, nd))
            scored.sort(key=lambda x: (-x[0], -x[1]))
            picked = [nd for _, _, nd in scored[:k]]
            cards = [
                {
                    "id": nd["id"],
                    "type": nd["type"],
                    "label": nd["label"],
                    "scope": "wefaber",
                    "tags": nd.get("tags", []),
                    "certainty": nd.get("certainty", 1),
                    "version": 1,
                    "updated_at": "2026-01-01T00:00:00.000Z",
                    "edges": 0,
                    "snippet": nd["content"][:160],
                    "matched_on": ["query"],
                }
                for nd in picked
            ]
            sc = {
                "snapshot_version": 7,
                "query": q,
                "matched": len(scored),
                "returned": len(cards),
                "truncated": len(scored) > len(cards),
                "filters": [],
                "cards": cards,
            }
        elif name == "get_node":
            nd = BY_ID.get(args.get("id"))
            if nd is None:
                return self._send(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": body.get("id"),
                        "result": {
                            "isError": True,
                            "content": [{"type": "text", "text": "Node not found"}],
                        },
                    },
                )
            sc = {
                "node": {
                    "id": nd["id"],
                    "type": nd["type"],
                    "label": nd["label"],
                    "content": nd["content"],
                    "tags": nd.get("tags", []),
                    "certainty": nd.get("certainty", 1),
                    "version": 1,
                    "org": "org.wefaber",
                    "updated_at": "2026-01-01T00:00:00.000Z",
                    "attrs": {},
                },
                "archived": False,
                "history": [{"version": 1, "updated_at": "2026-01-01T00:00:00.000Z"}],
                "edges": [],
            }
        else:
            return self._send(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "error": {"code": -32601, "message": f"unknown tool {name}"},
                },
            )
        self._send(
            200,
            {
                "jsonrpc": "2.0",
                "id": body.get("id"),
                "result": {
                    "content": [{"type": "text", "text": json.dumps(sc)}],
                    "structuredContent": sc,
                    "isError": False,
                },
            },
        )

    def _send(self, status, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class Stub:
    """Emite accion -> llamada -> <|end|>, y tras <|result|> responde copiando el resultado."""

    block_size = 1024

    def __init__(self, prompt, action, call):
        self.n = len(encode(prompt))
        self.act = SPECIAL_IDS[ACTION_TOKENS[action]]
        self.call = encode(call)
        self.wte = torch.nn.Embedding(50304, 2)

    def eval(self):
        return self

    def __call__(self, x):
        ctx = x[0].tolist()[self.n :]
        if not ctx:
            nxt = self.act
        elif END_ID not in ctx:
            k = len(ctx) - 1
            nxt = self.call[k] if k < len(self.call) else END_ID
        else:
            r = ctx.index(RESULT_ID)
            tail = ctx[r + 1 :]
            ans = SPECIAL_IDS[ACTION_TOKENS["answer"]]
            a = tail.index(ans) if ans in tail else None
            if a is None:
                nxt = ans
            else:
                res, done = tail[:a], tail[a + 1 :]
                nxt = res[len(done)] if len(done) < len(res) else END_ID
        lg = torch.zeros(1, x.size(1), 50304)
        lg[0, -1, nxt] = 10.0
        return lg, None


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()
url = f"http://127.0.0.1:{server.server_address[1]}"
try:
    client = WeGraphClient(url, TOKEN)
    retr = WeGraphRetriever(client)
    query = "Naekriaquu Industries sede"
    hits = retr.search_scored(query, 3)
    check(len(hits) > 0, "WeGraph devuelve tarjetas para la consulta")
    check(
        hits[0][0]["id"] == "fact.naekriaquu-industries.sede"
        and "Proxaedriam" in hits[0][0]["content"],
        f"top-1 y contenido mapeados: {hits[0][0]['id']}",
    )
    check(
        Handler.seen[0]["path"] == "/mcp"
        and Handler.seen[0]["auth"] == f"Bearer {TOKEN}"
        and Handler.seen[0]["body"]["params"]["name"] == "search_graph"
        and Handler.seen[1]["body"]["params"]["name"] == "get_node",
        "POST /mcp con bearer: search_graph y get_node",
    )
    check(
        "Proxaedriam" in hits[0][0]["content"] and len(hits) <= 3,
        "el cuerpo del nodo sale de get_node (no solo del snippet)",
    )

    # Router completo con retrieval real (search -> answer)
    prompt = "¿En qué ciudad está la sede de Naekriaquu Industries?"
    out = Router(Stub(prompt, "search", query), retriever=retr).run(prompt)
    check(
        out["action"] == "search"
        and out["retrieved"][0] == "fact.naekriaquu-industries.sede"
        and "Proxaedriam" in out["tool_result"],
        "Router.search usa el retrieval WeGraph y recupera el nodo",
    )
    check(
        "Naekriaquu Industries" in out["final"],
        "el modelo sigue tras el resultado y responde desde la tarjeta",
    )

    # eval_router.evaluate corre con retrieval WeGraph real
    ex = {
        "id": "wg-eval-1",
        "family": "hechos",
        "subtype": "held_out",
        "split": "test",
        "prompt": prompt,
        "target_action": "search",
        "target_text": query,
        "verify": {
            "kind": "search_query",
            "expected": {
                "entity": "Naekriaquu Industries",
                "node": "fact.naekriaquu-industries.sede",
            },
        },
        "entities": ["Naekriaquu Industries"],
    }
    rep = evaluate(
        Router(Stub(prompt, "search", query), retriever=retr),
        [ex],
        graph_by_id=BY_ID,
    )
    check(
        rep["overall"]["n"] == 1
        and rep["results"][0]["retrieval_hit"] is True
        and rep["overall"]["accuracy"] == 1.0,
        "evaluate() con retrieval WeGraph real: hit y accuracy 1",
    )

    # errores claros: token invalido, tool inexistente y URL faltante
    try:
        WeGraphClient(url, "otro").search_graph("x", 1)
        check(False, "token invalido deberia fallar")
    except WeGraphError as e:
        check("HTTP 401" in str(e), f"token invalido -> {e}")
    try:
        WeGraphClient(url, TOKEN).call_tool("nope", {})
        check(False, "tool inexistente deberia fallar")
    except WeGraphError as e:
        check("unknown tool" in str(e), f"tool inexistente -> {e}")
    try:
        make_retriever("wegraph", GRAPH, "", None)
        check(False, "sin URL deberia fallar")
    except WeGraphError as e:
        check("WEGRAPH_URL" in str(e), f"falta URL -> {e}")

    # local sigue disponible y graph.json es el fixture
    local = make_retriever("local", GRAPH)
    check(
        local.search("Naekriaquu Industries sede", 3)[0]["id"]
        == "fact.naekriaquu-industries.sede",
        "retrieval local (BM25) sobre el fixture graph.json",
    )
    check(
        nodes_from_result(
            {
                "cards": [
                    {"id": "x", "label": "X", "snippet": "solo snippet", "tags": []}
                ],
                "nodes": [],
            }
        )[0]["content"]
        == "solo snippet",
        "fallback a snippet si no vino el cuerpo del nodo",
    )
finally:
    server.shutdown()
    server.server_close()

print("PASS test_wegraph")
