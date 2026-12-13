import asyncio
import threading
from collections import deque
from time import perf_counter

import sounddevice as sd
from starlette.concurrency import run_in_threadpool

from . import interrupt, tts as tts_service
from .playback import PlaybackStream
from ..config import (
    GATE_ASSUMED_CHARS,
    GATE_LOOKAHEAD_CHUNKS,
    GATE_POLL_SECONDS,
    MAX_START_WAIT_SECONDS,
    START_MARGIN_SECONDS,
    STOP_LISTENING_ENABLED,
    STREAM_OPEN_SECONDS,
    TTS_IDLE_RATIO,
    TTS_SAMPLE_RATE,
)
from ..logging_config import log_event, txt_log


def write_blocks(stream, samples, abort_flag):
    # Step 2: Write 100 ms blocks and abort immediately if requested.
    block = int(TTS_SAMPLE_RATE * 0.1)
    underflow = False

    for start in range(0, len(samples), block):
        if abort_flag.is_set():
            stream.abort()
            return None
        if stream.write(samples[start:start + block].reshape(-1, 1)):
            underflow = True

    return underflow


class StreamingSpeechPipeline:
    """Coordinates streamed TTS, playback, interruption, and timing."""

    def __init__(
        self,
        tts_model,
        playback: PlaybackStream,
        whisper_model=None,
    ):
        # Step 3: Initialize queues, timing state, and interruption events.
        self.tts_model = tts_model
        self.playback = playback
        self.whisper_model = whisper_model
        self.text_queue = asyncio.Queue()
        self.audio_queue = asyncio.Queue()
        self.backlog = deque()
        self.speed = {"ratio": 1.0, "sec_per_char": 0.07}
        self.llm_done = {"value": False}
        self.spoken = []
        self.played = 0
        self.stream = None
        self.interrupted = asyncio.Event()
        self.playback_started = asyncio.Event()
        self.stop_listening = threading.Event()
        self.abort_audio = threading.Event()
        self.request_started = 0.0

    def at_ms(self) -> float:
        return round((perf_counter() - self.request_started) * 1000, 2)

    def current_text(self) -> str:
        return " ".join(self.spoken[max(0, self.played - 1): self.played + 1])

    async def tts_worker(self):
        # Step 4: Synthesize queued text chunks while Ollama continues generating.
        index = 0
        try:
            while True:
                wait_started = perf_counter()
                text = await self.text_queue.get()
                idle_wait_ms = round((perf_counter() - wait_started) * 1000, 2)
                if text is None:
                    return

                started = perf_counter()
                samples, sample_rate = await run_in_threadpool(
                    tts_service.synthesize,
                    self.tts_model,
                    text,
                )
                synth_seconds = perf_counter() - started
                audio_seconds = len(samples) / sample_rate
                self.speed["ratio"] = synth_seconds / audio_seconds
                self.speed["sec_per_char"] = audio_seconds / len(text)
                if self.backlog:
                    self.backlog.popleft()

                log_event(
                    "pipeline_tts_done",
                    chunk=index,
                    text=text[:60],
                    tts_idle_wait_ms=idle_wait_ms,
                    synth_ms=round(synth_seconds * 1000, 2),
                    audio_seconds=round(audio_seconds, 2),
                    ratio=round(self.speed["ratio"], 2),
                    at_ms=self.at_ms(),
                )
                await self.audio_queue.put((index, samples, sample_rate))
                index += 1
        finally:
            await self.audio_queue.put(None)

    async def play_chunk(self, item, player_wait_ms, stream_state):
        # Step 5: Play one synthesized chunk and record playback metrics.
        stream = self.playback.stream
        index, samples, sample_rate = item
        duration = len(samples) / sample_rate
        if sample_rate != TTS_SAMPLE_RATE:
            log_event(
                "pipeline_sample_rate_mismatch",
                expected=TTS_SAMPLE_RATE,
                got=sample_rate,
            )

        now = perf_counter()
        gap_before_ms = 0.0
        if stream_state["play_end"] is None or now > stream_state["play_end"]:
            if stream_state["play_end"] is not None:
                gap_before_ms = round((now - stream_state["play_end"]) * 1000, 2)
            stream_state["play_end"] = now
        stream_state["play_end"] += duration

        if index == 0:
            log_event("time_to_first_audio", time_to_first_audio_ms=self.at_ms())
            txt_log("Bianca is speaking.", {"TTFA_ms": self.at_ms()})
        self.playback_started.set()

        try:
            underflow = await run_in_threadpool(
                write_blocks,
                stream,
                samples,
                self.abort_audio,
            )
        except sd.PortAudioError:
            if self.interrupted.is_set():
                return
            raise

        if underflow is None:
            return

        stream_state["chunks_played"] += 1
        self.played = stream_state["chunks_played"]
        log_event(
            "pipeline_chunk_play",
            chunk=index,
            audio_seconds=round(duration, 2),
            player_wait_ms=player_wait_ms,
            gap_before_ms=gap_before_ms,
            underflow=bool(underflow),
            chunk_start_ms=self.at_ms(),
        )

    async def get_queued_audio(self, gate_open, held, first_ready):
        # Step 6: Wait for buffered audio or enforce the start-gate timeout.
        if gate_open or not held:
            return await self.audio_queue.get(), False

        remaining = MAX_START_WAIT_SECONDS - (perf_counter() - first_ready)
        try:
            item = await asyncio.wait_for(
                self.audio_queue.get(),
                timeout=min(max(remaining, 0.0), GATE_POLL_SECONDS),
            )
            return item, False
        except asyncio.TimeoutError:
            return None, True

    def needed_audio_seconds(self, upcoming_chars: int) -> float:
        # Step 7: Estimate enough buffered audio before starting playback.
        ratio = TTS_IDLE_RATIO if self.llm_done["value"] else self.speed["ratio"]
        predicted = ratio * self.speed["sec_per_char"] * upcoming_chars
        return predicted - STREAM_OPEN_SECONDS + START_MARGIN_SECONDS

    async def player(self):
        # Step 8: Open the speaker, apply the start gate, and play held chunks.
        stream_state = {"play_end": None, "chunks_played": 0}
        held = []
        gate_open = False
        first_ready = None

        try:
            # Start the already-open speaker device for this reply.
            await run_in_threadpool(self.playback.start_turn)

            while True:
                wait_started = perf_counter()
                item, timed_out = await self.get_queued_audio(
                    gate_open,
                    held,
                    first_ready,
                )
                player_wait_ms = round((perf_counter() - wait_started) * 1000, 2)

                if self.interrupted.is_set() or (item is None and not timed_out):
                    break
                if gate_open:
                    await self.play_chunk(item, player_wait_ms, stream_state)
                    continue

                if item is not None:
                    held.append((item, player_wait_ms))
                    first_ready = first_ready or perf_counter()

                buffered = sum(
                    len(samples) / rate
                    for (_, samples, rate), _wait in held
                )
                upcoming_chars = max(
                    list(self.backlog)[:GATE_LOOKAHEAD_CHUNKS],
                    default=0,
                )
                if upcoming_chars == 0 and not self.llm_done["value"]:
                    upcoming_chars = GATE_ASSUMED_CHARS

                needed = self.needed_audio_seconds(upcoming_chars)
                waited = perf_counter() - first_ready
                reason = None

                if upcoming_chars == 0:
                    reason = "nothing_queued"
                elif buffered >= needed:
                    reason = "buffer_ok"
                elif waited >= MAX_START_WAIT_SECONDS:
                    reason = "max_wait"
                else:
                    continue

                gate_open = True
                log_event(
                    "pipeline_start_gate",
                    reason=reason,
                    buffered_s=round(buffered, 2),
                    needed_s=round(needed, 2),
                    waited_ms=round(waited * 1000, 2),
                    held_chunks=len(held),
                    at_ms=self.at_ms(),
                )
                for held_item, held_wait in held:
                    await self.play_chunk(held_item, held_wait, stream_state)
                held.clear()

            for held_item, held_wait in held:
                if self.interrupted.is_set():
                    break
                await self.play_chunk(held_item, held_wait, stream_state)
        finally:
            if self.playback.is_open:
                started = perf_counter()
                await run_in_threadpool(self.playback.finish_turn)
                log_event(
                    "pipeline_playback_drained",
                    drain_ms=round((perf_counter() - started) * 1000, 2),
                    chunks=stream_state["chunks_played"],
                    at_ms=self.at_ms(),
                )

    async def produce(self, sentences):
        # Step 9: Convert streaming sentences into synthesis queue entries.
        index = 0
        async for sentence in sentences:
            log_event(
                "pipeline_sentence_ready",
                chunk=index,
                chars=len(sentence),
                text=sentence[:60],
                at_ms=self.at_ms(),
            )
            index += 1
            self.spoken.append(sentence)
            self.backlog.append(len(sentence))
            await self.text_queue.put(sentence)
        self.llm_done["value"] = True

    async def stop_watcher(self):
        # Step 10: Listen for a stop phrase after audio becomes audible.
        if self.whisper_model is None or not STOP_LISTENING_ENABLED:
            return

        await self.playback_started.wait()
        heard = await run_in_threadpool(
            interrupt.listen_for_stop,
            self.whisper_model,
            self.stop_listening,
            self.current_text,
        )
        if heard:
            self.interrupted.set()

    async def finish(self, producer, tts_task, player_task):
        # Step 11: Wait for normal text production and both worker tasks.
        error = None
        try:
            await producer
        except Exception as exc:
            error = exc

        await self.text_queue.put(None)
        await asyncio.gather(tts_task, player_task)
        if error is not None:
            raise error

    async def run(self, sentences, request_started):
        # Step 12: Launch all pipeline tasks and coordinate interruption or completion.
        self.request_started = request_started
        tts_task = asyncio.create_task(self.tts_worker())
        player_task = asyncio.create_task(self.player())
        producer = asyncio.create_task(self.produce(sentences))
        watcher = asyncio.create_task(self.stop_watcher())
        finish_task = asyncio.create_task(
            self.finish(producer, tts_task, player_task)
        )
        interrupt_wait = asyncio.create_task(self.interrupted.wait())
        was_interrupted = False

        try:
            await asyncio.wait(
                {finish_task, interrupt_wait},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if self.interrupted.is_set():
                was_interrupted = True
                log_event(
                    "pipeline_interrupted",
                    chunks_played=self.played,
                    at_ms=self.at_ms(),
                )
                txt_log("Bianca got interrupted.", None)
                self.abort_audio.set()
                self.audio_queue.put_nowait(None)
                producer.cancel()
                tts_task.cancel()
                await asyncio.wait({player_task}, timeout=2.0)
                await asyncio.wait(
                    {finish_task, producer, tts_task},
                    timeout=1.0,
                )
            else:
                finish_task.result()
        finally:
            self.stop_listening.set()
            interrupt_wait.cancel()
            watcher.cancel()
            await asyncio.gather(
                watcher,
                interrupt_wait,
                return_exceptions=True,
            )

        text = (
            " ".join(self.spoken[: self.played + 1])
            if was_interrupted
            else " ".join(self.spoken)
        )
        return text, was_interrupted
