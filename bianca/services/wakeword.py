
from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np

from openwakeword.model import Model

from ..config import WAKEWORD_MODEL_PATH as MODEL_PATH
from ..logging_config import log_event
from .audio import (
    FRAME_DURATION,
    INPUT_SAMPLE_RATE,
    WAKEWORD_SAMPLE_RATE,
    microphone_stream,
    read_resampled_frame,
    rms_volume,
)

WAKEWORD_THRESHOLD = 0.5

SILENCE_THRESHOLD = 0.010
SILENCE_DURATION = 0.8

PRE_ROLL_DURATION = 1.6
FOLLOW_UP_PRE_ROLL_DURATION = 0.4

MAX_COMMAND_DURATION = 20.0

# Follow-up speech detection
MIN_SPEECH_THRESHOLD = 0.006
NOISE_MULTIPLIER = 2.5
SPEECH_FRAMES_REQUIRED = 2


def load_model():
    """Load Bianca's custom wake-word model."""

    # Step 1: Verify the custom wake-word model exists.
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Wake-word model not found: {MODEL_PATH}"
        )

    return Model(
        wakeword_models=[str(MODEL_PATH)],
        inference_framework="onnx",
    )


def _capture_until_silence(
    stream,
    initial_frames,
    stop_event,
    silence_threshold,
):
    """Record speech until silence or the maximum duration."""
    # Step 2: Initialize the audio buffer and silence counter.

    command_frames = list(initial_frames)

    silence_frames_required = int(
        SILENCE_DURATION / FRAME_DURATION
    )

    silence_frames = 0
    recording_started = perf_counter()
    reason = "unknown"

    # Step 3: Keep recording until silence or the duration limit.
    while True:
        frame = read_resampled_frame(stream, stop_event)

        if frame is None:
            return np.array([], dtype=np.float32)

        command_frames.append(frame.copy())

        volume = rms_volume(frame)

        if volume < silence_threshold:
            silence_frames += 1
        else:
            silence_frames = 0

        elapsed = perf_counter() - recording_started

        if silence_frames >= silence_frames_required:
            print("Speech finished.")
            reason = "silence"
            break

        if elapsed >= MAX_COMMAND_DURATION:
            print("Maximum command duration reached.")
            reason = "max_duration"
            break

    audio = np.concatenate(command_frames)

    log_event(
        "capture_finished",
        reason=reason,
        audio_seconds=round(len(audio) / WAKEWORD_SAMPLE_RATE, 2),
        silence_threshold=round(float(silence_threshold), 4),
    )

    return audio


def listen_for_command(model, stop_event=None):
    """
    Wait for 'Bianca', then capture the command.

    Returns mono float32 audio sampled at 16 kHz.
    """

    # Step 4: Keep a short pre-roll buffer around the wake word.
    pre_roll_frames = int(
        PRE_ROLL_DURATION / FRAME_DURATION
    )

    audio_buffer = deque(maxlen=pre_roll_frames)

    print("Waiting for Bianca...")

    # Step 5: Open the microphone and search for "Bianca".
    with microphone_stream() as stream:

        # Phase 1: Wait for the wake word.
        # Step 5.1: Convert each frame and query openWakeWord.
        while True:
            audio_16k = read_resampled_frame(stream, stop_event)

            if audio_16k is None:
                return np.array([], dtype=np.float32)

            audio_buffer.append(audio_16k.copy())

            audio_int16 = np.clip(
                audio_16k * 32767,
                -32768,
                32767,
            ).astype(np.int16)

            predictions = model.predict(audio_int16)

            detected = any(
                float(score) >= WAKEWORD_THRESHOLD
                for score in predictions.values()
            )

            if detected:
                print("Bianca detected!")

                initial_frames = list(audio_buffer)

                model.reset()
                break

        # Phase 2: Capture the command.
        # Step 5.2: Capture the user's command after detection.
        print("Recording command...")

        return _capture_until_silence(
            stream,
            initial_frames,
            stop_event,
            SILENCE_THRESHOLD,
        )


def listen_for_follow_up(stop_event=None, timeout=10.0):
    """
    Wait for the user to start speaking without requiring
    the wake word.

    Returns empty audio if the timeout expires.
    """

    # Step 6: Prepare a short pre-roll and follow-up timeout.
    pre_roll_frames = int(
        FOLLOW_UP_PRE_ROLL_DURATION / FRAME_DURATION
    )

    audio_buffer = deque(maxlen=pre_roll_frames)

    print(
        f"Listening for a follow-up ({timeout:.0f}s)..."
    )

    # Step 7: Open the microphone and measure the noise floor.
    with microphone_stream() as stream:

        waiting_started = perf_counter()

        noise_floor = None
        speech_frames = 0

        # Phase 1: Wait for the user to start speaking.
        # Step 7.1: Detect sustained louder-than-noise speech.
        while True:
            if stop_event is not None and stop_event.is_set():
                return np.array([], dtype=np.float32)

            if perf_counter() - waiting_started >= timeout:
                print("Follow-up window expired.")
                return np.array([], dtype=np.float32)

            audio_16k = read_resampled_frame(stream, stop_event)

            if audio_16k is None:
                return np.array([], dtype=np.float32)

            volume = rms_volume(audio_16k)

            audio_buffer.append(audio_16k.copy())

            if noise_floor is None:
                noise_floor = volume
            else:
                threshold = max(
                    MIN_SPEECH_THRESHOLD,
                    noise_floor * NOISE_MULTIPLIER,
                )

                # Update the estimated background noise only
                # while the volume is below the speech threshold.
                if volume < threshold:
                    noise_floor = (
                        noise_floor * 0.95
                        + volume * 0.05
                    )

            threshold = max(
                MIN_SPEECH_THRESHOLD,
                noise_floor * NOISE_MULTIPLIER,
            )

            if volume >= threshold:
                speech_frames += 1
            else:
                speech_frames = 0

            if speech_frames >= SPEECH_FRAMES_REQUIRED:
                print("Follow-up detected!")

                initial_frames = list(audio_buffer)
                break

        # Phase 2: Record the follow-up.
        print("Recording follow-up...")

        return _capture_until_silence(
            stream,
            initial_frames,
            stop_event,
            threshold,
        )
