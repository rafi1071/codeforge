"""Headless HTTP API server exposing CODEFORGE Engine endpoints (/health, /v1/index, /v1/retrieve, /v1/solve, /v1/metrics)."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from codeforge.engine import CodeforgeEngine
from codeforge.models.adapters import TieredModelRegistry


def handle_api_request(
    engine: CodeforgeEngine, method: str, path: str, body: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    """Pure framework-agnostic router handling CODEFORGE HTTP endpoints."""
    payload = body or {}
    if method == "GET" and path == "/health":
        return 200, {"status": "ok", "service": "codeforge-engine"}
    if method == "GET" and path == "/v1/metrics":
        return 200, engine.metrics()
    if method == "POST" and path == "/v1/index":
        return 200, engine.index()
    if method == "POST" and path == "/v1/retrieve":
        query = str(payload.get("query", "")).strip()
        if not query:
            return 400, {"error": "Missing 'query' field"}
        return 200, engine.retrieve(
            query=query,
            target_files=list(payload.get("target_files") or []),
            strategy=payload.get("strategy"),
            token_budget=payload.get("token_budget"),
        )
    if method == "POST" and path == "/v1/solve":
        desc = str(payload.get("description", "")).strip()
        if not desc:
            return 400, {"error": "Missing 'description' field"}
        return 200, engine.solve(
            description=desc,
            task_id=str(payload.get("task_id", "api-solve")),
            target_files=list(payload.get("target_files") or []),
            test_command=list(payload.get("test_command") or []),
            apply_to_workspace=bool(payload.get("apply_to_workspace", False)),
        )
    return 404, {"error": f"Unknown route: {method} {path}"}


def serve_http(
    workspace_root: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    registry: TieredModelRegistry | None = None,
) -> None:
    """Start a lightweight stdlib HTTP server wrapping CodeforgeEngine."""
    engine = CodeforgeEngine(workspace_root, registry=registry)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, data = handle_api_request(engine, "GET", self.path)
            self._write_json(status, data)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._write_json(400, {"error": "Invalid JSON body"})
                return
            status, data = handle_api_request(engine, "POST", self.path, body)
            self._write_json(status, data)

        def _write_json(self, status: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        engine.close()
