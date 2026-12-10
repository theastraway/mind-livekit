"""A LiveKit voice agent with MIND memory.

    pip install mind-livekit "livekit-agents[silero]"
    export MIND_API_KEY=mind_...                       # https://m-i-n-d.ai > Settings > Developer > API Keys
    export LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
    python examples/voice_agent.py console             # talk to it in your terminal
    python examples/voice_agent.py dev                 # or join it to a LiveKit room

Tell it something ("I prefer window seats"), end the call, start a new one
and ask ("what seat do I like?"). The new session remembers through MIND.
"""

from livekit.agents import AgentServer, AgentSession, JobContext, cli
from livekit.plugins import silero

from mind_livekit import MindMemoryAgent

server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        stt="deepgram/nova-3",
        llm="openai/gpt-4.1-mini",
        tts="cartesia/sonic-3",
        vad=silero.VAD.load(),
    )
    await session.start(
        agent=MindMemoryAgent(instructions="You are a friendly, brief voice assistant."),
        room=ctx.room,
    )
    await session.generate_reply(instructions="Greet the user.")


if __name__ == "__main__":
    cli.run_app(server)
