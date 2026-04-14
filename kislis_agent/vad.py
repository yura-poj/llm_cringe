from __future__ import annotations

import numpy as np

from .config import AudioConfig

try:
    import webrtcvad
except Exception:  # pragma: no cover
    webrtcvad = None


class VoiceActivityDetector:
    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._vad = None
        self._energy_threshold = float(config.fallback_energy_threshold)
        if webrtcvad is not None:
            self._vad = webrtcvad.Vad(config.vad_aggressiveness)

    @property
    def energy_threshold(self) -> float:
        return self._energy_threshold

    def calibrate(self, frames: list[bytes]) -> float:
        energies: list[float] = []
        for frame in frames:
            pcm = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
            if pcm.size == 0:
                continue
            energies.append(float(np.mean(np.abs(pcm))))
        if not energies:
            return self._energy_threshold

        mean_energy = float(np.mean(energies))
        threshold = mean_energy * self.config.auto_calibration_multiplier
        threshold = max(threshold, float(self.config.auto_calibration_min_threshold))
        threshold = min(threshold, float(self.config.auto_calibration_max_threshold))
        self._energy_threshold = threshold
        return threshold

    def is_speech(self, frame_bytes: bytes) -> bool:
        if self._vad is not None:
            try:
                return self._vad.is_speech(frame_bytes, self.config.sample_rate_hz)
            except Exception:
                pass

        pcm = np.frombuffer(frame_bytes, dtype=np.int16).astype(np.float32)
        energy = float(np.mean(np.abs(pcm)))
        return energy >= self._energy_threshold
