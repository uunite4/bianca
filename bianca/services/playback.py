import sounddevice as sd

from ..config import TTS_SAMPLE_RATE


class PlaybackStream:
    """Keep the speaker device open and reuse it across conversation turns."""

    def __init__(self):
        self._stream = None

    @property
    def stream(self):
        if self._stream is None:
            raise RuntimeError("Playback stream has not been opened.")
        return self._stream

    @property
    def is_open(self):
        return self._stream is not None

    def open(self):
        if self._stream is not None:
            raise RuntimeError("Playback stream is already open.")

        self._stream = sd.OutputStream(
            samplerate=TTS_SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )

    def start_turn(self):
        if not self.stream.active:
            self.stream.start()

    def finish_turn(self):
        if self._stream is not None and self._stream.active:
            self._stream.stop()

    def close(self):
        if self._stream is None:
            return

        try:
            self.finish_turn()
        finally:
            self._stream.close()
            self._stream = None
