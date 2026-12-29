"""Cliente WeGraph real y retriever para el runtime.

WeGraph es el servicio de memoria del diseño (`docs/README.md`). El nodo en producción expone
`POST /mcp` (JSON-RPC Streamable HTTP) con las tools `search_graph` (tarjetas) y `get_node`
(cuerpo de un nodo). Su `/codemode/execute` con bearer directo responde HOST_ERROR ("one operation
per request: send programs to the WeFaber gateway"), así que el retrieval en vivo usa el MCP real.
`WEGRAPH_URL` apunta al nodo (por ejemplo `https://wegraph.wefaber.net` o uno local) y
`WEGRAPH_TOKEN` al bearer con scope `wegraph:read`.
"""

import json
import os
import urllib.error
import urllib.request


class WeGraphError(RuntimeError):
    """Falla de transporte, autenticación o ejecución del nodo WeGraph."""


class WeGraphClient:
    """Cliente JSON-RPC de `/mcp`: tools/call sobre WeGraph con bearer."""

    def __init__(
        self, url: str | None = None, token: str | None = None, timeout: float = 20.0
    ):
        self.url = (
            url if url is not None else (os.environ.get("WEGRAPH_URL") or "")
        ).rstrip("/")
        self.token = token if token is not None else os.environ.get("WEGRAPH_TOKEN")
        self.timeout = timeout
        self._id = 0
        if not self.url:
            raise WeGraphError(
                "falta WEGRAPH_URL (o --wegraph-url) para el retrieval WeGraph"
            )

    def _endpoint(self) -> str:
        if self.url.endswith("/mcp"):
            return self.url
        return self.url + "/mcp"

    def _rpc(self, payload: dict) -> dict:
        headers = {
            "content-type": "application/json",
            "accept": "application/json, text/event-stream",
            # urllib manda Python-urllib/x.y por defecto y Cloudflare lo corta con 1010.
            "user-agent": "cortex/0.10",
        }
        if self.token:
            headers["authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                ctype = resp.headers.get("content-type", "")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise WeGraphError(f"WeGraph HTTP {e.code}: {detail}") from None
        except urllib.error.URLError as e:
            raise WeGraphError(
                f"WeGraph inalcanzable en {self._endpoint()}: {e.reason}"
            ) from None
        try:
            if "text/event-stream" in ctype or raw.lstrip().startswith("event:"):
                data = [
                    line[len("data:") :].strip()
                    for line in raw.splitlines()
                    if line.startswith("data:")
                ]
                body = json.loads(data[-1]) if data else {}
            else:
                body = json.loads(raw)
        except json.JSONDecodeError:
            raise WeGraphError(
                f"WeGraph devolvió algo que no es JSON: {raw[:200]}"
            ) from None
        if "error" in body:
            err = body["error"] or {}
            raise WeGraphError(
                f"WeGraph {err.get('code', 'ERROR')}: {err.get('message', raw[:200])}"
            )
        return body

    def call_tool(self, name: str, arguments: dict) -> dict:
        """Llama una tool MCP y devuelve `structuredContent` (o parsea el texto si no vino)."""
        self._id += 1
        body = self._rpc(
            {
                "jsonrpc": "2.0",
                "id": self._id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        result = body.get("result")
        if not isinstance(result, dict):
            raise WeGraphError(
                f"WeGraph no devolvió result para {name}: {str(body)[:200]}"
            )
        if result.get("isError"):
            texts = [
                c.get("text", "")
                for c in result.get("content", [])
                if isinstance(c, dict)
            ]
            raise WeGraphError(f"WeGraph tool {name} falló: {' '.join(texts)[:300]}")
        sc = result.get("structuredContent")
        if isinstance(sc, dict):
            return sc
        texts = [
            c.get("text", "")
            for c in result.get("content", [])
            if isinstance(c, dict) and c.get("type") == "text"
        ]
        try:
            return json.loads(texts[0]) if texts else {}
        except json.JSONDecodeError:
            raise WeGraphError(
                f"WeGraph tool {name} no devolvió JSON estructurado"
            ) from None

    def search_graph(self, query: str, limit: int = 3) -> dict:
        return self.call_tool("search_graph", {"query": query, "limit": int(limit)})

    def get_node(self, node_id: str) -> dict:
        return self.call_tool("get_node", {"id": node_id})


def nodes_from_result(result: dict) -> list[dict]:
    """Mapea `{cards, nodes}` (o el resultado crudo de search_graph) a nodos de `Router`."""
    cards = result.get("cards") or []
    nodes = result.get("nodes") or []
    by_id = {n.get("id"): n for n in nodes if isinstance(n, dict)}
    out = []
    for c in cards:
        n = by_id.get(c.get("id")) or {}
        content = n.get("content") or c.get("snippet") or ""
        out.append(
            {
                "id": c.get("id") or n.get("id"),
                "label": n.get("label") or c.get("label") or "",
                "content": content,
                "tags": n.get("tags") or c.get("tags") or [],
                "type": n.get("type") or c.get("type") or "Conocimiento",
                "certainty": n.get("certainty", c.get("certainty")),
            }
        )
    return out


class WeGraphRetriever:
    """Retriever con la misma interfaz que `runtime.BM25` (`search`, `search_scored`)."""

    def __init__(self, client: WeGraphClient):
        self.client = client

    def search_scored(self, query: str, k: int = 3) -> list[tuple[dict, float]]:
        if not query.strip():
            return []
        result = self.client.search_graph(query, k)
        cards = result.get("cards") or []
        nodes = []
        for c in cards[:k]:
            detail = self.client.get_node(c["id"])
            node = detail.get("node") or {}
            nodes.append({**node, "id": node.get("id", c.get("id"))})
        mapped = nodes_from_result({"cards": cards, "nodes": nodes})[:k]
        # WeGraph ordena por relevancia; exponemos un score decreciente estable para los umbrales.
        return [(n, float(len(mapped) - i)) for i, n in enumerate(mapped)]

    def search(self, query: str, k: int = 3) -> list[dict]:
        return [n for n, _ in self.search_scored(query, k)]


def make_retriever(
    mode: str,
    graph: list[dict],
    url: str | None = None,
    token: str | None = None,
    timeout: float = 20.0,
):
    """`local`: BM25 sobre graph.json; `wegraph`: el servicio real por MCP."""
    if mode == "wegraph":
        return WeGraphRetriever(WeGraphClient(url, token, timeout))
    if mode != "local":
        raise ValueError(f"retrieval desconocido: {mode}")
    from runtime import BM25

    return BM25(graph)
