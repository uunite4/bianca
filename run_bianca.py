import faulthandler
faulthandler.enable()
import asyncio
import signal
import onnxruntime as ort
from time import perf_counter
from starlette.concurrency import run_in_threadpool

from kokoro_onnx import Kokoro
from faster_whisper import WhisperModel

from bianca.config import (
    KOKORO_MODEL_PATH,
    KOKORO_VOICES_PATH,
    WHISPER_MODEL_SIZE,
    WHISPER_DEVICE,
    WHISPER_COMPUTE_TYPE,
    TTS_NUM_THREADS,
    STOP_WHISPER_MODEL,
    STOP_WHISPER_THREADS,
)

from bianca.services import tts as tts_service
from bianca.app import App

from bianca.logging_config import logger, log_event, txt_log
from bianca.services.wakeword import load_model
from bianca.services.assistant import assistant_loop

import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Step 1: Create the Kokoro text-to-speech service.
def load_tts():
    """Load Kokoro, optionally with a fixed number of CPU threads."""

    if TTS_NUM_THREADS is None:
        return Kokoro(
            str(KOKORO_MODEL_PATH),
            str(KOKORO_VOICES_PATH),
        )

    options = ort.SessionOptions()
    options.intra_op_num_threads = TTS_NUM_THREADS

    session = ort.InferenceSession(
        str(KOKORO_MODEL_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    return Kokoro.from_session(
        session,
        str(KOKORO_VOICES_PATH),
    )

async def main():
    # Step 1: Initialize the application and shared shutdown event.
    app = App()
    stop_event = app.stop_event

    # Step 2: Handle termination requests from Ctrl+C or SIGTERM.
    def request_shutdown(signum, frame):
        logger.info("Shutdown requested.")
        stop_event.set()

    # Handle Ctrl+C.
    signal.signal(signal.SIGINT, request_shutdown)

    # Also handle termination signals where supported.
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_shutdown)

    try:
        # Step 3: Load all models and services.
        txt_log("Starting Bianca...", None)
        completeLoad = perf_counter()

        # Step 3.1: Load Kokoro and its voice model.
        started = perf_counter()
        logger.info("Loading Bianca's voice...")

        app.state.tts = load_tts()

        log_event(
            "tts_loaded",
            duration_ms=round(
                (perf_counter() - started) * 1000, 2
            ),
        )

        # Step 3.2: Load the main Whisper speech-recognition model.
        started = perf_counter()
        logger.info("Loading Whisper...")

        app.state.whisper = WhisperModel(
            WHISPER_MODEL_SIZE,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )

        log_event(
            "stt_loaded",
            duration_ms=round(
                (perf_counter() - started) * 1000, 2
            ),
        )

        # Step 3.3: Load a smaller Whisper model for stop phrase detection.
        if STOP_WHISPER_MODEL:
            started = perf_counter()
            logger.info("Loading the stop-phrase listener...")

            app.state.stop_whisper = WhisperModel(
                STOP_WHISPER_MODEL,
                device=WHISPER_DEVICE,
                compute_type=WHISPER_COMPUTE_TYPE,
                cpu_threads=STOP_WHISPER_THREADS,
            )

            log_event(
                "stop_whisper_loaded",
                duration_ms=round(
                    (perf_counter() - started) * 1000, 2
                ),
            )

        # Step 3.4: Load the custom Bianca wake-word model.
        started = perf_counter()
        logger.info("Loading Bianca's wake-word model...")

        app.state.wakeword_model = load_model()

        log_event(
            "wakeword_loaded",
            duration_ms=round(
                (perf_counter() - started) * 1000, 2
            ),
        )

        if stop_event.is_set():
            return

        # Step 4: Warm up Ollama and Kokoro before the first real request.
        started = perf_counter()
        logger.info("Warming up...")

        await app.ollama.warm_up()
        tts_service.synthesize(app.state.tts, "Hello there.")

        log_event(
            "warmup_done",
            duration_ms=round(
                (perf_counter() - started) * 1000, 2
            ),
        )

        # Step 4.1: Open the speaker once and reuse it for every reply.
        started = perf_counter()
        await run_in_threadpool(app.playback.open)
        log_event(
            "playback_stream_ready",
            duration_ms=round((perf_counter() - started) * 1000, 2),
        )

        # Step 5: Start the wake-word and conversation loop.
        txt_log("Bianca is ready.", {"ms": round((perf_counter() - completeLoad) * 1000, 2)})

        await assistant_loop(app)

    # Step 6: Shut down safely after normal exit or an error.
    finally:
        # Step 6.1: Stop any microphone listener still waiting.
        stop_event.set()

        # Step 6.2: Close the persistent speaker stream.
        await run_in_threadpool(app.playback.close)

        # Step 6.3: Release Kokoro's loaded voice resources.
        if app.state.tts is not None:
            app.state.tts.voices.close()
            app.state.tts = None
            logger.info("Bianca's voice has been unloaded.")

        # Step 6.4: Release references to the remaining models.
        app.state.whisper = None
        app.state.stop_whisper = None
        app.state.wakeword_model = None

        txt_log("Bianca shut down.", None)
        log_event("bianca_shutdown_complete")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        # Fallback in case the process receives an interrupt
        # before the custom signal handler is installed.
        print("\nBianca stopped.")
