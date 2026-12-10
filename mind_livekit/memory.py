"""MIND memory for LiveKit Agents: function tools, a session-start context hook, and an MCP helper."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Iterable

from livekit.agents import Agent, function_tool

from .client import MindClient, MindError, mind_api_key

logger = logging.getLogger("mind_livekit")

DEFAULT_MIND_MCP_URL = "https://www.m-i-n-d.ai/mcp"
MEMORY_TOOLS = ("mind_context", "mind_query", "mind_remember")
# "user" and "rules" answer in seconds. "priorities" and "recent" can take
# 20-60s on a large account, so they are opt-in.
DEFAULT_CONTEXT_SECTIONS = ("user", "rules")
CONTEXT_TIMEOUT_SECONDS = 30.0
CONTEXT_WAIT_SECONDS = 2.0

MEMORY_INSTRUCTIONS = """\
You have long-term memory in MIND.
- When the user tells you something worth keeping (a preference, a fact about
  them, a decision), call remember_fact with a short title and the fact.
- Before you answer anything about the user or the past, call recall first.
  Answer from what it returns. If it finds nothing, say you don't remember.
  Never invent a memory.
- Keep spoken answers short."""


# -- context hook --------------------------------------------------------------


def format_context(resp: dict[str, Any] | None, *, max_items: int = 40) -> str:
    """Turn a POST /context response into plain text lines, each fact dated."""
    lines: list[str] = []
    for section in (resp or {}).get("sections") or []:
        items = section.get("items") or []
        if section.get("status") not in (None, "ok") or not items:
            continue
        lines.append(f"{str(section.get('section', 'context')).capitalize()}:")
        for item in items:
            text = " ".join(str(item.get("text") or "").split())
            if not text:
                continue
            date = item.get("date")
            lines.append(f"- {text}" + (f" ({date})" if date else ""))
            if len(lines) >= max_items:
                return "\n".join(lines)
    return "\n".join(lines)


def with_context(instructions: str, context_text: str) -> str:
    """Append a MIND context block to an agent's instructions. No-op when the context is empty."""
    if not context_text.strip():
        return instructions
    return (
        f"{instructions.rstrip()}\n\n"
        "What MIND knows about this user (loaded at session start; treat it as"
        " background, and call recall for anything specific):\n"
        f"{context_text.strip()}"
    )


async def load_context(
    client: MindClient,
    *,
    sections: Iterable[str] = DEFAULT_CONTEXT_SECTIONS,
    for_task: str | None = None,
    max_tokens: int = 1500,
    timeout: float = CONTEXT_TIMEOUT_SECONDS,
) -> str:
    """Fetch and format MIND context. Returns "" (and logs) on any failure, so a call never stalls."""
    try:
        resp = await asyncio.wait_for(
            client.context(sections=list(sections), for_task=for_task, max_tokens=max_tokens),
            timeout=timeout,
        )
    except (MindError, asyncio.TimeoutError) as exc:
        logger.warning("MIND context not loaded: %s", exc or type(exc).__name__)
        return ""
    return format_context(resp)


# -- function tools --------------------------------------------------------------


async def _matching_entries(client: MindClient, question: str, limit: int) -> list[str]:
    """Text search, then fetch each hit: search results carry titles but not content."""
    hits = [e for e in await client.search_entries(question, limit=limit)
            if e.get("entry_id") and not e.get("superseded")]
    full = await asyncio.gather(
        *(client.get_entry(str(e["entry_id"])) for e in hits),
        return_exceptions=True,
    )
    out = []
    for hit, entry in zip(hits, full):
        if isinstance(entry, BaseException):
            entry = hit
        content = " ".join(str(entry.get("content") or "").split())[:600]
        out.append(f"- {entry.get('title') or 'Untitled'}: {content}".rstrip(": "))
    return out


def mind_tools(client: MindClient, *, tags: list[str] | None = None) -> list[Any]:
    """LiveKit function tools bound to a MindClient: remember_fact and recall."""

    @function_tool
    async def remember_fact(title: str, fact: str) -> str:
        """Save a fact about the user to long-term memory (MIND).

        Args:
            title: A short plain name for the fact, e.g. "Seat preference".
            fact: The fact itself, in one or two full sentences.
        """
        try:
            entry_id = await client.remember(title, fact, tags=tags)
        except MindError as exc:
            logger.warning("MIND remember failed: %s", exc)
            return "Could not save that to memory right now."
        return f"Saved to memory (id {entry_id})."

    @function_tool
    async def recall(question: str) -> str:
        """Look up the user's long-term memory (MIND) before answering about them or the past.

        Args:
            question: What to look up, e.g. "What seat does the user prefer?"
        """
        parts: list[str] = []
        # Text search sees a memory the moment it is saved; the graph index can lag by minutes.
        try:
            lines = await _matching_entries(client, question, 3)
            if lines:
                parts.append("Matching memories:\n" + "\n".join(lines))
        except MindError as exc:
            logger.warning("MIND search failed: %s", exc)
        try:
            answer = (await client.query(question, max_context_tokens=1500)).strip()
            if answer:
                parts.append("Related context from MIND:\n" + answer[:3000])
        except MindError as exc:
            logger.warning("MIND query failed: %s", exc)
        return "\n\n".join(parts) if parts else "Nothing in memory about that."

    return [remember_fact, recall]


# -- agent ---------------------------------------------------------------------------


class MindMemoryAgent(Agent):
    """A LiveKit Agent with MIND memory.

    On session start it loads MIND context into its instructions, and it carries
    the remember_fact and recall tools. Pass any other Agent argument through.
    """

    def __init__(
        self,
        *,
        instructions: str,
        mind: MindClient | None = None,
        context_sections: Iterable[str] = DEFAULT_CONTEXT_SECTIONS,
        context_for_task: str | None = None,
        context_max_tokens: int = 1500,
        context_wait: float = CONTEXT_WAIT_SECONDS,
        memory_instructions: str = MEMORY_INSTRUCTIONS,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.mind = mind or MindClient()
        self.mind_context_text = ""
        self._context_sections = tuple(context_sections)
        self._context_for_task = context_for_task
        self._context_max_tokens = context_max_tokens
        self._context_wait = context_wait
        self._context_task: asyncio.Task[None] | None = None
        base = f"{instructions.rstrip()}\n\n{memory_instructions}" if memory_instructions else instructions
        super().__init__(
            instructions=base,
            tools=[*mind_tools(self.mind), *(tools or [])],
            **kwargs,
        )

    async def on_enter(self) -> None:
        """Load MIND context into the instructions.

        Waits up to context_wait seconds so the first reply usually has it; if
        MIND is slower, the agent starts anyway and the context is added when it
        arrives. A failure leaves the base instructions in place.
        """
        self._context_task = asyncio.create_task(self._load_and_apply_context())
        try:
            await asyncio.wait_for(asyncio.shield(self._context_task), self._context_wait)
        except asyncio.TimeoutError:
            logger.info("MIND context still loading; the agent starts without it for now")

    async def _load_and_apply_context(self) -> None:
        text = await load_context(
            self.mind,
            sections=self._context_sections,
            for_task=self._context_for_task,
            max_tokens=self._context_max_tokens,
        )
        if not text:
            return
        try:
            await self.update_instructions(with_context(self.instructions, text))
        except RuntimeError as exc:  # the agent left the session before MIND answered
            logger.info("MIND context arrived after the agent exited: %s", exc)
            return
        self.mind_context_text = text

    async def wait_for_context(self) -> str:
        """Wait for the session-start context load to finish. Returns the context text ("" if none)."""
        if self._context_task is not None:
            try:
                await asyncio.shield(self._context_task)
            except asyncio.CancelledError:
                if not self._context_task.cancelled():
                    raise
        return self.mind_context_text

    async def on_exit(self) -> None:
        # The client stays open: the same agent can be handed control again.
        # Close a shared client yourself with `await mind.aclose()` at shutdown.
        if self._context_task is not None and not self._context_task.done():
            self._context_task.cancel()


# -- MCP --------------------------------------------------------------------------


def mind_mcp_server(
    *,
    tools: Iterable[str] | None = MEMORY_TOOLS,
    url: str | None = None,
    api_key: str | None = None,
    timeout: float = 30,
) -> Any:
    """MIND's MCP server for an Agent's mcp_servers list (needs livekit-agents[mcp]).

    By default only the memory tools are exposed; pass tools=None for all of them.
    """
    from livekit.agents.llm.mcp import MCPServerHTTP

    return MCPServerHTTP(
        url=url or os.environ.get("MIND_MCP_URL") or DEFAULT_MIND_MCP_URL,
        transport_type="streamable_http",
        allowed_tools=list(tools) if tools is not None else None,
        headers={"X-API-Key": mind_api_key(api_key)},
        timeout=timeout,
    )
