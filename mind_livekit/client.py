"""A small async client for MIND's REST API (https://m-i-n-d.ai/developer/v1).

It uses httpx2, which livekit-agents already depends on, so this package adds
no HTTP dependency of its own. Every call sends the key as the X-API-Key
header and checks that MIND answered with JSON: a mis-routed path can return
an HTML page with status 200, and that must never read as "no memories".
"""

from __future__ import annotations

import os
from typing import Any

import httpx2

DEFAULT_MIND_BASE_URL = "https://m-i-n-d.ai"
DEFAULT_TIMEOUT = httpx2.Timeout(30.0, read=90.0)


class MindError(RuntimeError):
    """MIND answered with an error, a non-JSON body, or could not be reached."""


def mind_api_key(key: str | None = None) -> str:
    """The MIND API key: the argument, else MIND_API_KEY. Read at call time, never at import."""
    key = (key or os.environ.get("MIND_API_KEY", "")).strip()
    if not key:
        raise MindError(
            "Set MIND_API_KEY. Create a key at https://m-i-n-d.ai under"
            " Settings, Developer, API Keys."
        )
    return key


def mind_base_url(url: str | None = None) -> str:
    return (url or os.environ.get("MIND_BASE_URL") or DEFAULT_MIND_BASE_URL).rstrip("/")


class MindClient:
    """Async MIND REST client. Use one per worker process or per session.

        async with MindClient() as mind:
            await mind.remember("Seat preference", "Prefers window seats.")
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        source: str = "livekit-agents",
        transport: httpx2.AsyncBaseTransport | None = None,
        timeout: httpx2.Timeout | float = DEFAULT_TIMEOUT,
    ) -> None:
        self.source = source
        self._http = httpx2.AsyncClient(
            base_url=mind_base_url(base_url) + "/developer/v1",
            headers={"X-API-Key": mind_api_key(api_key), "User-Agent": "mind-livekit"},
            timeout=timeout,
            transport=transport,
        )

    async def __aenter__(self) -> MindClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            resp = await self._http.request(method, path, **kwargs)
        except httpx2.HTTPError as exc:
            raise MindError(f"MIND {method} {path}: {type(exc).__name__}") from exc
        if resp.status_code >= 400:
            detail = resp.text[:300]
            raise MindError(f"MIND {method} {path}: HTTP {resp.status_code} {detail}")
        if resp.status_code == 204 or not resp.content:
            return None
        ctype = resp.headers.get("content-type", "")
        if "json" not in ctype:
            raise MindError(f"MIND {method} {path}: expected JSON, got {ctype or 'no content type'}")
        return resp.json()

    # -- memory --------------------------------------------------------------

    async def context(
        self,
        *,
        sections: list[str] | None = None,
        for_task: str | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """POST /context: identity, rules, priorities and recent activity, each fact dated."""
        body: dict[str, Any] = {}
        if sections:
            body["sections"] = sections
        if for_task:
            body["for_task"] = for_task
        if max_tokens:
            body["max_tokens"] = max_tokens
        return await self._request("POST", "/context", json=body)

    async def query(self, query: str, *, max_context_tokens: int = 4000) -> str:
        """POST /query in retrieve-only mode: raw graph context, 0 credits, no MIND LLM."""
        data = await self._request("POST", "/query", json={
            "query": query,
            "retrieve_only": True,
            "max_context_tokens": max_context_tokens,
        })
        return str((data or {}).get("response") or "")

    async def remember(self, title: str, content: str, *, tags: list[str] | None = None) -> str:
        """POST /entries: a PRIVATE entry. Returns its id."""
        body: dict[str, Any] = {"title": title, "content": content, "tags": tags or [self.source]}
        data = await self._request("POST", "/entries", json=body) or {}
        entry_id = data.get("entry_id") or data.get("id")
        if not entry_id:
            raise MindError("MIND POST /entries: no id in the response")
        return str(entry_id)

    async def search_entries(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        """GET /entries/search: text search over entries. Sees brand-new entries right away."""
        data = await self._request("GET", "/entries/search", params={"query": query, "limit": limit})
        return list((data or {}).get("entries") or [])

    async def get_entry(self, entry_id: str) -> dict[str, Any]:
        return await self._request("GET", f"/entries/{entry_id}") or {}

    async def delete_entry(self, entry_id: str) -> None:
        await self._request("DELETE", f"/entries/{entry_id}")
