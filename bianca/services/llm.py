from time import perf_counter
import json

import httpx

from ..config import (
    OLLAMA_URL_BASE,
    OLLAMA_URL_CHAT,
    LLM_MODEL,
    LLM_NUM_THREAD,
)
from ..logging_config import log_event


class LLMError(Exception):
    """Raised when the LLM request fails or returns nothing."""


class OllamaClient:
    """Small HTTP client for complete and streaming Ollama chat requests."""

    def __init__(
        self,
        base_url: str = OLLAMA_URL_BASE,
        chat_path: str = OLLAMA_URL_CHAT,
        model: str = LLM_MODEL,
        num_thread: int | None = LLM_NUM_THREAD,
        timeout: float = 180.0,
    ):
        # Step 1: Configure the Ollama endpoint, model, and HTTP timeout.
        self.base_url = base_url
        self.chat_url = base_url + chat_path
        self.model = model
        self.options = (
            {"num_thread": num_thread} if num_thread else {}
        )
        self.timeout = timeout

    def _validate_messages(self, messages: list[dict]) -> None:
        # Step 2: Reject requests that have no conversation context.
        if not messages:
            raise ValueError("At least one message is required")

    def _stats(self, data: dict) -> dict:
        # Step 3: Convert Ollama timing and token fields into readable metrics.
        stats = {
            "load_duration_ms": round(data.get("load_duration", 0) / 1_000_000, 2),
            "prompt_eval_duration_ms": round(data.get("prompt_eval_duration", 0) / 1_000_000, 2),
            "generation_duration_ms": round(data.get("eval_duration", 0) / 1_000_000, 2),
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "generated_tokens": data.get("eval_count", 0),
        }
        duration = stats["generation_duration_ms"]
        tokens = stats["generated_tokens"]
        stats["tokens_per_second"] = (
            round(tokens / (duration / 1000), 2)
            if duration > 0
            else 0
        )
        return stats

    async def generate_stream(self, messages: list[dict], request_id: str):
        # Step 4: Validate the conversation and prepare streaming metrics.
        self._validate_messages(messages)
        started = perf_counter()
        first_piece_ms = None
        received_text = False
        thinking_chars = 0

        log_event(
            "chat_stream_started",
            request_id=request_id,
            messages_count=len(messages),
            input_characters=sum(len(message["content"]) for message in messages),
        )

        try:
            # Step 5: Open the streaming HTTP request to Ollama.
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST",
                    self.chat_url,
                    json={
                        "model": self.model,
                        "messages": messages,
                        "stream": True,
                        "keep_alive": -1,
                        "think": False,
                        "options": self.options,
                    },
                ) as response:
                    response.raise_for_status()
                    # Step 6: Parse one JSON response line at a time.
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        data = json.loads(line)
                        piece = data.get("message", {}).get("content", "")
                        thinking_chars += len(data.get("message", {}).get("thinking", ""))
                        # Step 7: Yield answer text immediately as Ollama produces it.
                        if piece:
                            if first_piece_ms is None:
                                first_piece_ms = round((perf_counter() - started) * 1000, 2)
                            received_text = True
                            yield piece
                        if data.get("done"):
                            # Step 8: Log final timing and token metrics.
                            stats = self._stats(data)
                            log_event(
                                "chat_stream_completed",
                                request_id=request_id,
                                model=self.model,
                                first_piece_ms=first_piece_ms,
                                total_duration_ms=round((perf_counter() - started) * 1000, 2),
                                thinking_chars=thinking_chars,
                                **stats,
                            )
                            break
        except httpx.HTTPError as error:
            log_event("chat_failed", request_id=request_id, error=str(error))
            raise LLMError(f"Could not reach Ollama: {error}") from error

        if not received_text:
            # Step 9: Fail clearly if Ollama returned no visible answer text.
            log_event("chat_failed", request_id=request_id, error="Ollama returned an empty response")
            raise LLMError("Ollama returned an empty response.")

    async def warm_up(self) -> None:
        # Step 10: Send a tiny request to preload the Ollama model.
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                await client.post(
                    self.chat_url,
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": "Hi"}],
                        "stream": False,
                        "keep_alive": -1,
                        "options": {**self.options, "num_predict": 1},
                        "think": False,
                    },
                )
        except httpx.HTTPError as error:
            log_event("llm_warmup_failed", error=str(error))