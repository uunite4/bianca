import re
import uuid
from time import perf_counter

from starlette.concurrency import run_in_threadpool

from . import stt
from .chunking import sentence_stream
from .speech_pipeline import StreamingSpeechPipeline
from ..logging_config import log_event, txt_log


END_PHRASES = {
    "thanks",
    "thank you",
    "thanks a lot",
    "thanks so much",
    "thank you very much",
    "thank you so much",
}

def is_end_conversation_phrase(text: str) -> bool:
    # Step 1: Normalize punctuation and ignore Bianca at the ends.
    normalized = re.sub(r"[^\w\s]", "", text.lower())
    words = normalized.split()

    if words and words[0] == "bianca":
        words = words[1:]
    if words and words[-1] == "bianca":
        words = words[:-1]

    return " ".join(words) in END_PHRASES


def clean_transcription(text: str) -> str:
    # Step 2: Remove the wake word if Whisper kept it in the transcript.
    return re.sub(
        r"^\s*bianca\b[\s,.:;!?-]*",
        "",
        text,
        count=1,
        flags=re.IGNORECASE,
    ).strip()


async def transcribe_turn(whisper_model, audio) -> tuple[dict, str]:
    # Step 3: Run Whisper in a worker thread and clean the resulting text.
    transcription = await run_in_threadpool(
        stt.transcribe_audio,
        whisper_model,
        audio,
    )
    return transcription, clean_transcription(transcription["text"])


def add_turn_to_history(messages: list[dict], user_text: str, reply: str) -> None:
    # Step 4: Store one user message and one assistant message.
    messages.append({"role": "user", "content": user_text})
    messages.append({"role": "assistant", "content": reply})


async def process_turn(
    whisper_model,
    tts_model,
    messages: list[dict],
    ollama_client,
    playback,
    audio=None,
    stop_whisper_model=None,
):
    # Step 5: Start timing a complete conversation turn.
    request_started = perf_counter()
    stt_started = perf_counter()

    # Step 5.1: Transcribe and inspect the captured audio.
    transcription, user_text = await transcribe_turn(whisper_model, audio)
    raw_text = transcription["text"]
    language = transcription["language"]
    end_conversation = is_end_conversation_phrase(raw_text)

    # Step 5.2: Stop early when Whisper heard nothing useful.
    if not user_text:
        log_event(
            "conversation_empty",
            stt_duration_ms=round((perf_counter() - stt_started) * 1000, 2),
        )
        return {"status": "empty", "text": "", "reply": None}

    log_event(
        "conversation_transcribed",
        text=user_text,
        language=language,
        stt_duration_ms=round((perf_counter() - stt_started) * 1000, 2),
        audio_seconds=round(len(audio) / 16000, 2),
        end_conversation=end_conversation,
        history_messages=len(messages),
    )

    txt_log("User message", {"": user_text})

    # Step 5.3: Create the conversation payload for Ollama.
    request_id = str(uuid.uuid4())[:8]
    conversation_messages = [
        *messages,
        {"role": "user", "content": user_text},
    ]
    # Step 5.4: Stream Ollama text and convert it into speakable chunks.
    stream = ollama_client.generate_stream(
        conversation_messages,
        request_id,
    )

    raw_parts = []

    async def record(pieces):
        async for piece in pieces:
            raw_parts.append(piece)
            yield piece

    # Step 5.5: Synthesize and play the streamed reply.
    pipeline = StreamingSpeechPipeline(
        tts_model=tts_model,
        playback=playback,
        whisper_model=stop_whisper_model or whisper_model,
    )
    sentences = sentence_stream(record(stream))
    reply, was_interrupted = await pipeline.run(sentences, request_started)

    # Step 5.6: Save what was heard and what Bianca replied.
    add_turn_to_history(
        messages,
        user_text,
        reply if was_interrupted else "".join(raw_parts),
    )

    total_ms = round((perf_counter() - request_started) * 1000, 2)
    log_event("conversation_turn_completed", total_duration_ms=total_ms)
    txt_log("Bianca finished speaking.", {"reply": reply, "ms": total_ms})

    status = (
        "interrupted"
        if was_interrupted
        else "end-conversation"
        if end_conversation
        else "completed"
    )
    return {
        "status": status,
        "text": user_text,
        "language": language,
        "reply": reply,
        "request_id": request_id,
        "total_duration_ms": total_ms,
    }
