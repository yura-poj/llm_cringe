from __future__ import annotations

import queue
from typing import Optional

import sounddevice as sd

from .config import AudioConfig


class MicrophoneStream:
    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=2000)
        self._stream: Optional[sd.RawInputStream] = None

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        del frames, time_info
        if status:
            return
        chunk = bytes(indata)
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            # Drop old chunks to keep real-time behavior.
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put_nowait(chunk)

    def __enter__(self) -> "MicrophoneStream":
        self._stream = sd.RawInputStream(
            samplerate=self.config.sample_rate_hz,
            blocksize=self.config.frame_samples,
            channels=self.config.channels,
            dtype="int16",
            callback=self._callback,
        )
        self._stream.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def read_frame(self, timeout_seconds: float = 1.0) -> Optional[bytes]:
        try:
            data = self._queue.get(timeout=timeout_seconds)
            if len(data) == self.config.frame_bytes:
                return data
            return None
        except queue.Empty:
            return None

