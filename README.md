# mind-livekit

Persistent memory for [LiveKit Agents](https://docs.livekit.io/agents/), backed by [MIND](https://m-i-n-d.ai).

A voice agent forgets everything when the call ends. With `mind-livekit` it:

- **loads what it knows about the user at session start.** MIND context goes into the agent's instructions in `on_enter`, so the first reply can already use it.
- **saves facts as the user says them.** The `remember_fact` tool writes a private MIND entry.
- **recalls before it answers.** The `recall` tool searches MIND, so a fact saved one call ago is found in the next one.

It works with any LLM, STT, TTS or realtime model LiveKit supports. Python 3.11+ and `livekit-agents` 1.9+.

## Quickstart

```bash
pip install git+https://github.com/theastraway/mind-livekit
export MIND_API_KEY=mind_...   # https://m-i-n-d.ai > Settings > Developer > API Keys
```

Swap `Agent` for `MindMemoryAgent`:

```python
from livekit.agents import AgentServer, AgentSession, JobContext, cli
from mind_livekit import MindMemoryAgent

server = AgentServer()

@server.rtc_session()
async def entrypoint(ctx: JobContext):
    session = AgentSession(stt="deepgram/nova-3", llm="openai/gpt-4.1-mini", tts="cartesia/sonic-3")
    await session.start(
        agent=MindMemoryAgent(instructions="You are a friendly, brief voice assistant."),
        room=ctx.room,
    )

if __name__ == "__main__":
    cli.run_app(server)
```

Run `python agent.py console` and say "I prefer window seats". Hang up, start again and ask "what seat do I like?". A full example is in [examples/voice_agent.py](examples/voice_agent.py).

## What you get

| Piece | What it does |
| --- | --- |
| `MindMemoryAgent(instructions=..., **agent_kwargs)` | An `Agent` with the two tools and the session-start context hook. Any other `Agent` argument (llm, tts, tools, mcp_servers...) passes through. |
| `mind_tools(client)` | Just the `remember_fact` and `recall` function tools, for your own `Agent` subclass. |
| `load_context(client)` and `with_context(instructions, text)` | The context hook as plain functions, for your own `on_enter`. |
| `mind_mcp_server()` | MIND's MCP server as a LiveKit `MCPServerHTTP`, limited to `mind_context`, `mind_query` and `mind_remember` by default. Pass `tools=None` for MIND's full toolset (to-dos, CRM, projects...). |
| `MindClient` | A small async client for MIND's REST API (`/developer/v1`), on the `httpx2` LiveKit already ships. |

### Session-start context, without stalling the call

MIND context can take a few seconds. `on_enter` waits up to `context_wait` seconds (default 2). If MIND is slower, the agent starts talking and the context is added to its instructions when it arrives. If MIND is down, the agent runs on its base instructions and logs a warning. It never fails the call.

```python
MindMemoryAgent(
    instructions="...",
    context_sections=("user", "rules", "priorities"),  # default ("user", "rules")
    context_for_task="booking travel",                 # focus the context
    context_wait=2.0,
)
```

### Your own agent class

```python
from livekit.agents import Agent
from mind_livekit import MindClient, load_context, mind_tools, with_context

mind = MindClient()

class Concierge(Agent):
    def __init__(self):
        super().__init__(instructions="You are a hotel concierge.", tools=mind_tools(mind))

    async def on_enter(self):
        text = await load_context(mind, for_task="hotel guest requests")
        await self.update_instructions(with_context(self.instructions, text))
```

### MCP instead of function tools

```python
from livekit.agents import Agent
from mind_livekit import mind_mcp_server

agent = Agent(instructions="...", mcp_servers=[mind_mcp_server()])
```

## Configuration

| Env var | Default | |
| --- | --- | --- |
| `MIND_API_KEY` | (required) | Read when a client is created, never at import. |
| `MIND_BASE_URL` | `https://m-i-n-d.ai` | REST base. |
| `MIND_MCP_URL` | `https://www.m-i-n-d.ai/mcp` | For `mind_mcp_server()`. |

Memories are saved as **private** MIND entries, tagged `livekit-agents` (change with `MindClient(source=...)` or `mind_tools(client, tags=[...])`).

## Tests and the live check

```bash
pip install -e ".[test]"
pytest -q                      # real AgentSessions against a fake MIND; no network, no key
MIND_API_KEY=mind_... python -m mind_check.check
```

Run these from a clone of this repo: `mind_check` is a repo-only harness and is not shipped in the PyPI wheel. It runs the whole path against real MIND with a scripted model (no LLM key, no cost):

1. A writer `MindMemoryAgent` saves a fact with a random marker.
2. A fresh reader `MindMemoryAgent`, with no shared chat history, loads MIND context, which must reach the model's instructions. It then answers from `recall`.
3. The check deletes the test entry and confirms search no longer finds it.

CI runs the tests on Python 3.11, 3.12 and 3.13, then the live check against a MIND test account. A recorded run is in [verified/](verified/).

## License

MIT

## Release

Releases are published to PyPI from a maintainer's machine, not from GitHub Actions (Actions is turned off on theastraway repos).

1. Bump the version and merge to `main`.
2. Run `~/.claude/scripts/pypi-publish-all.sh mind-livekit` on the release Mac. It builds the sdist and wheel, runs `twine check --strict`, uploads with an account-scoped PyPI API token, and confirms the new version on PyPI. A version already on PyPI is skipped.
