
import asyncio

from starlette.concurrency import run_in_threadpool

from . import wakeword, conversation
from ..logging_config import log_event, txt_log

from ..config import FOLLOW_UP_TIMEOUT


async def assistant_loop(app):
    """
    Main assistant loop:

    Wake word -> command -> response -> follow-up window
    -> repeat or return to wake-word listening.
    """

    # Step 1: Collect all services and shared state needed by the loop.
    model = app.state.wakeword_model
    whisper_model = app.state.whisper
    stop_whisper_model = app.state.stop_whisper
    tts_model = app.state.tts
    messages = app.state.conversation_messages
    stop_event = app.stop_event

    log_event("assistant_started")

    print("\nBianca is ready. Say 'Bianca' to wake her.")
    print("Press Ctrl+C to stop.\n")

    while not stop_event.is_set():
        try:
            # Step 2: Wait in a worker thread until someone says "Bianca".
            audio = await run_in_threadpool(
                wakeword.listen_for_command,
                model,
                stop_event,
            )

            if stop_event.is_set():
                break

            if audio.size == 0:
                continue

            log_event("wakeword_command_captured")
            txt_log("Wake word detected.", None)

            # Step 3: Process the command and any accepted follow-ups.
            while audio.size > 0 and not stop_event.is_set():

                async with app.state.conversation_lock:
                    # Step 3.1: Run one complete transcription/reply/playback turn.
                    result = await conversation.process_turn(
                        whisper_model,
                        tts_model,
                        messages,
                        app.ollama,
                        app.playback,
                        audio,
                        stop_whisper_model,
                    )

                log_event(
                    "assistant_turn_finished",
                    status=result["status"],
                )

                if stop_event.is_set():
                    break

                # Step 3.2: Enter follow-up mode only after a completed turn.
                if result["status"] != "completed":
                    break

                # Step 3.3: Wait briefly for speech without another wake word.
                audio = await run_in_threadpool(
                    wakeword.listen_for_follow_up,
                    stop_event,
                    FOLLOW_UP_TIMEOUT,
                )

                if stop_event.is_set():
                    break

                if audio.size > 0:
                    log_event("follow_up_captured")

        except asyncio.CancelledError:
            raise

        except Exception as error:
            # Step 4: Log loop errors and pause before trying again.
            log_event(
                "assistant_error",
                error=str(error),
            )

            print(f"Assistant error: {error}")

            if not stop_event.is_set():
                await asyncio.sleep(2)

    log_event("assistant_stopped")
    print("\nBianca has stopped.")
