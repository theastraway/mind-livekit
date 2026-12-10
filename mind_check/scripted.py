"""A scripted LiveKit LLM: decides tool calls with fixed rules, so the check costs nothing.

It speaks the real livekit.agents.llm.LLM interface. AgentSession runs the
real tool calls, so everything between the model and MIND is the production path.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from livekit.agents import llm
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

from . import rules

MIND_CONTEXT_HEADER = "What MIND knows about this user"


def _turn_items(chat_ctx: llm.ChatContext) -> tuple[str, str, list[Any]]:
    """(system text, last user text, items after the last user message)."""
    items = list(chat_ctx.items)
    system, last_user, idx = "", "", -1
    for i, item in enumerate(items):
        if getattr(item, "type", "") != "message":
            continue
        if item.role in ("system", "developer"):
            system += (item.text_content or "") + "\n"
        elif item.role == "user":
            last_user, idx = item.text_content or "", i
    return system, last_user, items[idx + 1:]


class ScriptedLLM(llm.LLM):
    """role "writer": call remember_fact once, then confirm.
    role "reader": call recall once, then answer with the color found next to the marker.
    """

    def __init__(self, role: str, *, marker: str, color: str | None = None) -> None:
        super().__init__()
        self.role, self.marker, self.color = role, marker, color
        self.saw_mind_context = False
        self.tool_outputs: list[str] = []

    @property
    def model(self) -> str:
        return f"scripted-{self.role}"

    def chat(self, *, chat_ctx: llm.ChatContext, tools: list[Any] | None = None,
             conn_options: Any = DEFAULT_API_CONNECT_OPTIONS, **_: Any) -> llm.LLMStream:
        return _ScriptedStream(self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options)

    def decide(self, chat_ctx: llm.ChatContext) -> tuple[str, dict[str, Any] | str]:
        system, _user, after = _turn_items(chat_ctx)
        self.saw_mind_context = self.saw_mind_context or MIND_CONTEXT_HEADER in system
        outputs = [it for it in after if getattr(it, "type", "") == "function_call_output"]
        if self.role == "writer":
            if not outputs:
                return "remember_fact", {
                    "title": rules.memory_title(self.marker),
                    "fact": rules.memory_content(self.marker, self.color or ""),
                }
            return "text", "Saved. I'll remember that."
        if not outputs:
            return "recall", {"question": f"favorite color for marker {self.marker}"}
        text = "\n".join(str(o.output) for o in outputs)
        self.tool_outputs.append(text)
        color = rules.find_color_near_marker(text, self.marker)
        if color:
            return "text", f"The favorite color for marker {self.marker} is {color}."
        return "text", "I don't remember that."


class _ScriptedStream(llm.LLMStream):
    async def _run(self) -> None:
        kind, payload = self._llm.decide(self._chat_ctx)  # type: ignore[attr-defined]
        if kind == "text":
            delta = llm.ChoiceDelta(role="assistant", content=str(payload))
        else:
            delta = llm.ChoiceDelta(role="assistant", tool_calls=[llm.FunctionToolCall(
                name=kind, arguments=json.dumps(payload), call_id=f"call_{uuid.uuid4().hex[:12]}",
            )])
        self._event_ch.send_nowait(llm.ChatChunk(id=uuid.uuid4().hex, delta=delta))
