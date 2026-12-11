from contextlib import contextmanager

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from ..config import MICROPHONE_ID


INPUT_SAMPLE_RATE = 48000
WAKEWORD_SAMPLE_RATE = 16000
FRAME_DURATION = 0.08
INPUT_FRAME_SIZE = 3840


def rms_volume(audio: np.ndarray) -> float:
    # Step 1: Calculate the average loudness of one microphone frame.
    return float(np.sqrt(np.mean(audio ** 2)))


def read_resampled_frame(stream, stop_event=None) -> np.ndarray | None:
    # Step 2: Stop immediately if shutdown was requested.
    if stop_event is not None and stop_event.is_set():
        return None

    # Step 3: Read one 80 ms frame from the 48 kHz microphone.
    frame, overflowed = stream.read(INPUT_FRAME_SIZE)

    if stop_event is not None and stop_event.is_set():
        return None

    # Step 4: Warn when the microphone could not keep up.
    if overflowed:
        print("Warning: microphone input overflowed")

    # Step 5: Keep the first channel and resample it to 16 kHz.
    mono = frame[:, 0]
    return resample_poly(mono, up=1, down=3).astype(np.float32)


@contextmanager
def microphone_stream():
    # Step 6: Open a shared microphone stream for a listening operation.
    with sd.InputStream(
        samplerate=INPUT_SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=INPUT_FRAME_SIZE,
        device=MICROPHONE_ID,
    ) as stream:
        yield stream
