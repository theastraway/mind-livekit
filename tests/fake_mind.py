"""An in-memory fake of MIND's /developer/v1 REST API, served through httpx2.MockTransport."""

from __future__ import annotations

import asyncio
import json
import uuid

import httpx2


class FakeMind:
    def __init__(self, *, key: str = "mind_test", context_status: str = "ok", html_for: str | None = None,
                 context_delay: float = 0.0):
        self.context_delay = context_delay
        self.key = key
        self.entries: dict[str, dict] = {}
        self.calls: list[tuple[str, str]] = []
        self.context_status = context_status
        self.html_for = html_for  # a path that answers with an HTML page, like a mis-routed SPA

    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.handle)

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        if self.context_delay and request.url.path.endswith("/context"):
            await asyncio.sleep(self.context_delay)
        return self._route(request)

    def _route(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path.removeprefix("/developer/v1")
        self.calls.append((request.method, path))
        if request.headers.get("x-api-key") != self.key:
            return httpx2.Response(401, json={"error": "invalid key"})
        if path == self.html_for:
            return httpx2.Response(200, text="<!doctype html><html></html>", headers={"content-type": "text/html"})
        body = json.loads(request.content or b"{}") if request.method == "POST" else {}

        if request.method == "POST" and path == "/context":
            return httpx2.Response(200, json={
                "sections": [
                    {"section": "user", "status": self.context_status,
                     "items": [{"text": "Name: Test User.", "date": "2026-12-10", "source": "profile"}]},
                    {"section": "rules", "status": "ok", "items": []},
                ],
                "max_tokens": body.get("max_tokens"),
            })
        if request.method == "POST" and path == "/entries":
            eid = str(uuid.uuid4())
            self.entries[eid] = {"entry_id": eid, "title": body["title"], "content": body["content"],
                                 "tags": body.get("tags", [])}
            return httpx2.Response(200, json={"id": eid, "title": body["title"]})
        if request.method == "POST" and path == "/query":
            # Mimic index lag: the graph query never sees new entries.
            return httpx2.Response(200, json={"response": "", "empty": True})
        if request.method == "GET" and path == "/entries/search":
            q = request.url.params.get("query", "").lower()
            words = [w for w in q.split() if len(w) > 3]
            hits = [e for e in self.entries.values()
                    if any(w in (e["title"] + " " + e["content"]).lower() for w in words)]
            # Like MIND: search hits carry the title but not the content.
            return httpx2.Response(200, json={"entries": [{**h, "content": None} for h in hits],
                                                  "total": len(hits)})
        if path.startswith("/entries/"):
            eid = path.rsplit("/", 1)[1]
            if eid not in self.entries:
                return httpx2.Response(404, json={"error": "not found"})
            if request.method == "DELETE":
                del self.entries[eid]
                return httpx2.Response(200, json={"deleted": True})
            return httpx2.Response(200, json=self.entries[eid])
        return httpx2.Response(404, json={"error": "no route"})
