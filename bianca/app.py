import asyncio
import threading
from dataclasses import dataclass, field
from typing import Any

from .services.llm import OllamaClient
from .services.playback import PlaybackStream


@dataclass
class AppState:
    # Step 1: Store the models and data shared across assistant services.
    tts: Any = None
    whisper: Any = None
    stop_whisper: Any = None
    wakeword_model: Any = None
    conversation_messages: list[dict] = field(default_factory=list)
    conversation_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class App:
    # Step 2: Keep application state, Ollama, and shutdown control together.
    state: AppState = field(default_factory=AppState)
    stop_event: threading.Event = field(default_factory=threading.Event)
    ollama: OllamaClient = field(default_factory=OllamaClient)
    # Step 3: Own the speaker device for the lifetime of the app.
    playback: PlaybackStream = field(default_factory=PlaybackStream)
