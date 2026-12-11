import numpy as np

from ..config import (
    TTS_VOICE,
    TTS_SPEED,
    TTS_LANGUAGE,
    SENTENCE_PAUSE_SECONDS,
    CLAUSE_PAUSE_SECONDS,
)
def synthesize(tts_model, text: str):
    """
    Generate raw audio for one chunk of text.
    Returns (float32 samples, sample_rate).
    """

    # Step 1: Find the final punctuation and choose a natural pause.
    last = text.rstrip().rstrip("\"'”’)]")[-1:]

    if last in {".", "!", "?"}:
        pause_seconds = SENTENCE_PAUSE_SECONDS
        spoken = text
    elif last in {",", ";", ":"}:
        pause_seconds = CLAUSE_PAUSE_SECONDS
        spoken = text
    else:
        # Step 2: Give unfinished text a final period and sentence pause.
        pause_seconds = SENTENCE_PAUSE_SECONDS
        spoken = f"{text}."

    # Step 3: Generate raw Kokoro audio for the speaking text.
    audio, sample_rate = tts_model.create(
        spoken,
        voice=TTS_VOICE,
        speed=TTS_SPEED,
        lang=TTS_LANGUAGE,
    )

    # Step 4: Append silence after the chunk so speech does not run together.
    pause = np.zeros(int(sample_rate * pause_seconds), dtype=np.float32)

    return np.concatenate([audio.astype(np.float32), pause]), sample_rate