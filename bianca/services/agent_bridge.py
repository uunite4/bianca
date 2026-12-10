import asyncio
from pathlib import Path
from time import perf_counter
import httpx

from agent_mini import config as am_config
from agent_mini import loop as am_loop
from agent_mini import memory as am_memory
from agent_mini import providers as am_providers

from ..config import (
    BASE_DIR,
    LLM_MODEL,
    OLLAMA_URL_BASE,
    ENABLED_TOOLS,
)
from ..logging_config import log_event
from ..tools.simple_notes import register_notes_tool


DEFAULT_MEMORY_PATH = BASE_DIR / "data" / "agent_memory.json"
DEFAULT_WORKSPACE_PATH = BASE_DIR / "data" / "workspace"

_STREAM_SENTINEL = object()

SPEAKER_RUNTIME_RULES = """
Plain spoken text only—no markdown, lists, emojis, or raw tool syntax.
Never mention reply length or apologize for how short or long a reply is.
""".strip()


def load_ollama_system_prompt(base_url: str, model_name: str) -> str:
    """Fetch the SYSTEM prompt defined in the Ollama model/Modelfile via /api/show."""
    url = f"{base_url.rstrip('/')}/api/show"
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.post(url, json={"model": model_name})
            resp.raise_for_status()
            data = resp.json()
        modelfile_system = (data.get("system") or "").strip()
        if modelfile_system:
            return f"{modelfile_system}\n\n{SPEAKER_RUNTIME_RULES}"
    except Exception as exc:
        log_event("modelfile_prompt_fallback", model=model_name, error=str(exc))

    return SPEAKER_RUNTIME_RULES


class BiancaAgentBridge:
    """Wraps agent-mini's Memory, Tools, and AgentLoop for Bianca."""

    def __init__(
        self,
        model_name: str = LLM_MODEL,
        ollama_base_url: str = OLLAMA_URL_BASE,
        memory_path: Path = DEFAULT_MEMORY_PATH,
        workspace_path: Path = DEFAULT_WORKSPACE_PATH,
    ):
        memory_path.parent.mkdir(parents=True, exist_ok=True)
        workspace_path.mkdir(parents=True, exist_ok=True)

        system_prompt = load_ollama_system_prompt(ollama_base_url, model_name)

        cfg = am_config.with_defaults(
            {
                "provider": "ollama",
                "workspace": str(workspace_path),
                "providers": {
                    "ollama": {
                        "baseUrl": ollama_base_url,
                        "model": model_name,
                        "think": False,
                        "keepAlive": -1,
                    }
                },
                "agent": {
                    "showThinking": False,
                    "systemPrompt": system_prompt,
                },
            }
        )

        self.config = cfg
        self.memory = am_memory.Memory(path=memory_path)
        self.provider = am_providers.create_provider(cfg)

        self.agent = am_loop.AgentLoop(
            provider=self.provider,
            config=self.config,
            memory=self.memory,
        )

        # Register custom tools directly onto AgentLoop's own Tools registry
        register_notes_tool(self.agent.tools)

        # Keep only explicitly allowed tools so prompts stay lean and fast
        if hasattr(self.agent.tools, "_tools") and isinstance(self.agent.tools._tools, dict):
            allowed = set(ENABLED_TOOLS)
            self.agent.tools._tools = {
                name: tool
                for name, tool in self.agent.tools._tools.items()
                if name in allowed
            }

    async def warm_up(self) -> None:
        """Warm the provider and agent loop so turn 1 is fast."""
        warmup_history: list[dict] = []
        await self.agent.run("hi", warmup_history)

    async def stream_turn(
        self,
        user_text: str,
        history_messages: list[dict],
        request_id: str,
        raw_parts: list[str] | None = None,
    ):
        """Yield streamed text deltas from AgentLoop as they arrive."""

        started = perf_counter()
        queue: asyncio.Queue[str | object] = asyncio.Queue()

        prior_conversation = [
            {"role": m["role"], "content": m["content"]}
            for m in history_messages
            if m.get("role") in {"user", "assistant"} and isinstance(m.get("content"), str)
        ]

        async def on_stream(delta: str):
            if delta:
                await queue.put(delta)

        async def on_tool_event(event):
            if getattr(event, "result", None) is None:
                return

            log_event(
                "agent_tool_event",
                request_id=request_id,
                tool=getattr(event, "name", "unknown"),
                is_error=bool(getattr(event, "is_error", False)),
                duration_ms=round(float(getattr(event, "duration", 0.0)) * 1000, 2),
            )

        async def _runner():
            try:
                reply = await self.agent.run(
                    user_text,
                    prior_conversation,
                    on_stream=on_stream,
                    on_tool_event=on_tool_event,
                )
                final_text = (reply or "").strip()
                if raw_parts is not None:
                    raw_parts.append(final_text)

                log_event(
                    "agent_turn_completed",
                    request_id=request_id,
                    duration_ms=round((perf_counter() - started) * 1000, 2),
                    reply_chars=len(final_text),
                )
            finally:
                await queue.put(_STREAM_SENTINEL)

        runner_task = asyncio.create_task(_runner())

        try:
            while True:
                item = await queue.get()
                if item is _STREAM_SENTINEL:
                    break
                yield str(item)
        finally:
            if not runner_task.done():
                runner_task.cancel()
                try:
                    await runner_task
                except asyncio.CancelledError:
                    pass

    async def close(self) -> None:
        for obj in (self.agent, self.provider):
            close_fn = getattr(obj, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if asyncio.iscoroutine(res):
                        await res
                except Exception:
                    pass