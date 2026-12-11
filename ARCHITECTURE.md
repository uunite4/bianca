# Bianca Architecture

## Runtime entry points

- `run_bianca.py` starts the local voice application.
- `server/main.py` exposes HTTP endpoints for chat and speech.
- `tests/` contains small manual model/audio checks and focused unit tests.

## Main voice flow

```text
run_bianca.py
  -> App
  -> load TTS, Whisper, and wake-word models
  -> assistant_loop(App)

assistant_loop
  -> wakeword: wait for "Bianca"
  -> conversation: handle one turn
  -> wakeword: wait for a follow-up
  -> repeat

conversation.process_turn
  -> stt: transcribe the user's audio
  -> OllamaClient: stream the LLM response
  -> chunking: turn streamed text into speakable chunks
  -> StreamingSpeechPipeline: synthesize, buffer, and play chunks
  -> interrupt: stop playback for a recognized stop phrase
  -> append user and assistant messages to history
```

## Application state

`bianca/app.py` defines:

- `AppState`: loaded models, conversation history, and the conversation lock.
- `App`: shared application state, the Ollama client, and shutdown event.

The voice entry point creates one `App` and passes it to the assistant loop. This replaces a nested `SimpleNamespace` with a visible, typed state object.

## Services

- `assistant.py` owns the wake-word/follow-up loop and turn sequencing.
- `wakeword.py` opens the microphone and detects a command or follow-up.
- `stt.py` transcribes recorded 16 kHz audio.
- `llm.py` contains `OllamaClient`, the Ollama HTTP API, streaming, warm-up, and metrics.
- `chunking.py` cleans and divides the generated text.
- `speech_pipeline.py` synthesizes and plays streamed chunks and coordinates interruption.
- `interrupt.py` listens for stop phrases during playback.
- `conversation.py` coordinates one transcription-to-history turn.
- `audio.py` contains shared microphone reading, resampling, and RMS helpers.
- `playback.py` opens the speaker device once, restarts its stream between replies, and closes it at application shutdown.
- `config.py` contains project paths and tunable values.
- `logging_config.py` defines structured event logging.

## Concurrency

The assistant remains asynchronous, while blocking audio and model operations run in thread pools. The speech pipeline uses separate tasks for:

1. Producing text chunks.
2. Synthesizing text chunks.
3. Playing synthesized audio.
4. Listening for interruption.

This separation allows the app to begin speaking while Ollama is still generating the remainder of a reply.

The output device is opened once during startup. Each reply starts the existing stream and drains/stops it at turn completion; the underlying device is only closed during application shutdown.

## Ollama

`OllamaClient` owns the Ollama URL, model name, thread options, HTTP timeout,
streaming responses, warm-up, and HTTP/empty-response errors. The voice app uses
only streaming responses and warm-up; complete non-streaming chat is not part of
the active assistant API.

## Shared audio

`services/audio.py` is the single location for:

- 48 kHz microphone input
- 80 ms frame reads
- resampling to 16 kHz
- RMS volume calculation
- a context-managed microphone stream

Wake-word and stop-listener code reuse these helpers instead of duplicating resampling and volume logic.
