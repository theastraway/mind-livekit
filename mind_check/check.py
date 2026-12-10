"""Live check: a LiveKit agent remembers a fact in MIND, a fresh agent recalls it.

    python -m mind_check.check

It runs two real AgentSessions (text mode, no room, no audio) with a scripted
model, so it needs no LLM key and costs nothing:
  1. writer: MindMemoryAgent loads MIND context on enter, then saves a fact
     with the remember_fact tool.
  2. reader: a fresh MindMemoryAgent (no shared chat history) loads MIND
     context on enter, which must reach the model's instructions, then
     answers from the recall tool.
  3. cleanup: deletes the test entry and confirms search no longer finds it.

Env:
  MIND_API_KEY         required. Never printed.
  MIND_BASE_URL        optional, default https://m-i-n-d.ai
  READ_ATTEMPTS        reader attempts (default 3), READ_WAIT_SECONDS between them (default 10).
  KEEP_TEST_MEMORY=1   keep the test entry. By default the check deletes it.
  TRANSCRIPT           path for a JSON transcript (no secrets, no private MIND
                       text: only tool names, args, result sizes and flags).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import sys
from typing import Any

from livekit.agents import AgentSession

from mind_livekit import MindClient, MindError, MindMemoryAgent, mind_api_key

from . import rules
from .scripted import ScriptedLLM

INSTRUCTIONS = "You are a friendly voice assistant."


async def run_turn(mind: MindClient, model: ScriptedLLM, user_input: str) -> dict[str, Any]:
    """One fresh agent in one fresh session: on_enter runs, then one user turn."""
    agent = MindMemoryAgent(instructions=INSTRUCTIONS, mind=mind)
    calls, results, final = [], [], ""
    async with AgentSession(llm=model) as session:
        await session.start(agent)
        await agent.wait_for_context()  # the check needs it before the turn; a live call need not wait
        run = await session.run(user_input=user_input)
        for ev in run.events:
            item = ev.item
            if ev.type == "function_call":
                calls.append({"tool": item.name, "args": json.loads(item.arguments or "{}")})
            elif ev.type == "function_call_output":
                text = str(item.output or "")
                results.append({
                    "tool": item.name,
                    "chars": len(text),
                    "is_error": bool(item.is_error),
                    "_text": text,  # kept in memory only, never written out
                })
            elif ev.type == "message" and item.role == "assistant":
                final = item.text_content or final
    return {
        "context_loaded": bool(agent.mind_context_text),
        "context_reached_model": model.saw_mind_context,
        "calls": calls,
        "results": results,
        "final": final.strip(),
    }


def public(step: dict[str, Any]) -> dict[str, Any]:
    return {**step, "results": [{k: v for k, v in r.items() if k != "_text"} for r in step["results"]]}


def finish(transcript: dict[str, Any], ok: bool, reason: str) -> int:
    transcript["result"] = {"pass": ok, "reason": reason}
    path = os.environ.get("TRANSCRIPT")
    if path:
        with open(path, "w") as f:
            json.dump(transcript, f, indent=2)
            f.write("\n")
    print(("PASS: " if ok else "FAIL: ") + reason)
    return 0 if ok else 1


async def amain() -> int:
    mind_api_key()  # fail fast if unset
    attempts = int(os.environ.get("READ_ATTEMPTS", "3"))
    wait = float(os.environ.get("READ_WAIT_SECONDS", "10"))
    marker = os.environ.get("MIND_MARKER") or rules.new_marker()
    color = os.environ.get("MIND_COLOR") or rules.pick_color()
    title = rules.memory_title(marker)
    transcript: dict[str, Any] = {
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model": "scripted",
        "marker": marker,
        "expected_color": color,
        "steps": [],
    }

    async with MindClient(source="livekit-mind-check") as mind:
        # 1. Writer saves the fact.
        w = await run_turn(mind, ScriptedLLM("writer", marker=marker, color=color),
                           f"Please remember: {rules.memory_content(marker, color)}")
        transcript["steps"].append({"agent": "writer", **public(w)})
        saved = [r for r in w["results"] if r["tool"] == "remember_fact" and not r["is_error"]]
        ids = rules.extract_ids(saved[-1]["_text"]) if saved else []
        if not ids:
            return finish(transcript, False, "writer did not save to MIND")
        item_id = ids[0]
        print(f"writer saved {title!r} (id {item_id[:8]}-...), context loaded: {w['context_loaded']}")

        # 2. A fresh reader recalls it.
        ok, reason = False, "not run"
        for attempt in range(1, attempts + 1):
            r = await run_turn(mind, ScriptedLLM("reader", marker=marker),
                               f"What is the favorite color for marker {marker}?")
            transcript["steps"].append({"agent": f"reader attempt {attempt}", **public(r)})
            for res in r["results"]:
                print(f"  reader: {res['tool']:<14} -> {res['chars']:,} chars,"
                      f" marker {'found' if marker in res['_text'] else 'not found'}")
            ok, reason = rules.evaluate(color, r["final"], [c["tool"] for c in r["calls"]])
            if ok and not (r["context_loaded"] and r["context_reached_model"]):
                ok, reason = False, "MIND context was not loaded into the reader's instructions"
            print(f"reader attempt {attempt}: {r['final']!r} -> {reason}"
                  f" (context loaded: {r['context_loaded']}, reached model: {r['context_reached_model']})")
            if ok or attempt == attempts:
                break
            await asyncio.sleep(wait)

        # 3. Clean up directly, then confirm it is gone.
        if os.environ.get("KEEP_TEST_MEMORY") == "1":
            transcript["cleanup"] = "kept (KEEP_TEST_MEMORY=1)"
        else:
            try:
                await mind.delete_entry(item_id)
                left = [e for e in await mind.search_entries(marker, limit=10)
                        if marker in str(e.get("title", "")) + str(e.get("content", ""))]
                gone = not left
            except MindError as exc:
                print(f"cleanup error: {exc}")
                gone = False
            transcript["cleanup"] = "deleted, search confirms gone" if gone else "NOT confirmed gone"
            print(f"cleanup: {transcript['cleanup']}")
            if not gone:
                return finish(transcript, False, f"test entry {item_id} not cleaned up")

    return finish(transcript, ok, reason)


def main() -> None:
    sys.exit(asyncio.run(amain()))


if __name__ == "__main__":
    main()
