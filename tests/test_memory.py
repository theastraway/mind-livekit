from __future__ import annotations

import asyncio

import pytest
from livekit.agents import AgentSession

from mind_check import rules
from mind_check.scripted import ScriptedLLM
from mind_livekit import (
    MindClient,
    MindError,
    MindMemoryAgent,
    format_context,
    load_context,
    mind_api_key,
    mind_mcp_server,
    with_context,
)
from tests.fake_mind import FakeMind


def client_for(fake: FakeMind) -> MindClient:
    return MindClient(api_key=fake.key, transport=fake.transport())


def test_key_is_read_lazily(monkeypatch):
    monkeypatch.delenv("MIND_API_KEY", raising=False)
    with pytest.raises(MindError, match="Set MIND_API_KEY"):
        mind_api_key()
    monkeypatch.setenv("MIND_API_KEY", " mind_x ")
    assert mind_api_key() == "mind_x"


def test_format_context_skips_empty_and_failed_sections():
    resp = {"sections": [
        {"section": "user", "status": "ok", "items": [{"text": "Likes  tea.", "date": "2026-12-01"}]},
        {"section": "rules", "status": "ok", "items": []},
        {"section": "recent", "status": "error", "items": [{"text": "x"}]},
    ]}
    assert format_context(resp) == "User:\n- Likes tea. (2026-12-01)"
    assert format_context(None) == ""


def test_with_context():
    assert with_context("Be brief.", "") == "Be brief."
    out = with_context("Be brief.", "User:\n- Likes tea.")
    assert out.startswith("Be brief.\n\nWhat MIND knows") and out.endswith("- Likes tea.")


def test_client_rejects_html_and_errors():
    async def go():
        fake = FakeMind(html_for="/context")
        async with client_for(fake) as mind:
            with pytest.raises(MindError, match="expected JSON"):
                await mind.context()
            with pytest.raises(MindError, match="HTTP 404"):
                await mind.get_entry("nope")
        async with MindClient(api_key="wrong", transport=fake.transport()) as bad:
            with pytest.raises(MindError, match="HTTP 401"):
                await bad.search_entries("x")
    asyncio.run(go())


def test_load_context_never_raises():
    async def go():
        async with client_for(FakeMind(html_for="/context")) as mind:
            assert await load_context(mind) == ""
        async with client_for(FakeMind()) as mind:
            assert "Name: Test User." in await load_context(mind)
    asyncio.run(go())


def test_mcp_server_helper(monkeypatch):
    monkeypatch.setenv("MIND_API_KEY", "mind_x")
    server = mind_mcp_server()
    assert server is not None
    monkeypatch.delenv("MIND_API_KEY")
    with pytest.raises(MindError):
        mind_mcp_server()


async def _turn(mind, model, text, **agent_kw):
    agent = MindMemoryAgent(instructions="You are a voice assistant.", mind=mind, **agent_kw)
    async with AgentSession(llm=model) as session:
        await session.start(agent)
        await agent.wait_for_context()
        result = await session.run(user_input=text)
    return agent, result


def test_remember_then_recall_end_to_end():
    """Writer and a fresh reader through real AgentSessions; the reader recalls via search fallback."""
    async def go():
        fake = FakeMind()
        marker, color = rules.new_marker(), "teal"
        async with client_for(fake) as mind:
            writer = ScriptedLLM("writer", marker=marker, color=color)
            w_agent, w = await _turn(mind, writer, f"Remember: {rules.memory_content(marker, color)}")
            assert [e.item.name for e in w.events if e.type == "function_call"] == ["remember_fact"]
            assert len(fake.entries) == 1
            (entry,) = fake.entries.values()
            assert entry["title"] == rules.memory_title(marker) and color in entry["content"]

            reader = ScriptedLLM("reader", marker=marker)
            r_agent, r = await _turn(mind, reader, f"What is the favorite color for marker {marker}?")
            answer = [e.item.text_content for e in r.events
                      if e.type == "message" and e.item.role == "assistant"][-1]
            ok, reason = rules.evaluate(color, answer, ["recall"])
            assert ok, reason
            # The on_enter hook put MIND context into the instructions the model saw.
            assert r_agent.mind_context_text and reader.saw_mind_context
            assert "Name: Test User." in r_agent.instructions
        assert ("POST", "/context") in fake.calls and ("POST", "/query") in fake.calls
    asyncio.run(go())


def test_agent_starts_without_context_when_mind_fails():
    async def go():
        fake = FakeMind(html_for="/context")
        async with client_for(fake) as mind:
            reader = ScriptedLLM("reader", marker="lkmind-00000000")
            agent, r = await _turn(mind, reader, "What is the favorite color for marker lkmind-00000000?")
        assert agent.mind_context_text == "" and not reader.saw_mind_context
        answer = [e.item.text_content for e in r.events if e.type == "message"][-1]
        assert answer == "I don't remember that."
    asyncio.run(go())


def test_slow_context_does_not_block_start():
    """MIND slower than context_wait: on_enter returns, context lands when it arrives."""
    async def go():
        fake = FakeMind(context_delay=0.5)
        async with client_for(fake) as mind:
            agent = MindMemoryAgent(instructions="Base.", mind=mind, context_wait=0.05)
            async with AgentSession(llm=ScriptedLLM("reader", marker="lkmind-00000000")) as session:
                loop = asyncio.get_running_loop()
                t0 = loop.time()
                await session.start(agent)
                assert loop.time() - t0 < 0.4
                assert agent.mind_context_text == ""
                assert "Name: Test User." in await agent.wait_for_context()
                assert "Name: Test User." in agent.instructions
    asyncio.run(go())
