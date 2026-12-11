
from ..logging_config import log_event


def transcribe_audio(whisper_model, audio):
    """
    Transcribe an already-recorded 16 kHz mono audio array.
    """

    # Step 1: Send already-recorded 16 kHz audio to Whisper.
    segments, info = whisper_model.transcribe(
        audio,
        language="en",
        beam_size=1,
        vad_filter=True,
    )

    # Step 2: Join Whisper segments into one clean transcript.
    text = " ".join(
        segment.text.strip()
        for segment in segments
    ).strip()

    # Step 3: Record the transcription and detected language.
    log_event(
        "transcription",
        text=text,
        language=info.language,
    )

    return {
        "text": text,
        "language": info.language,
    }