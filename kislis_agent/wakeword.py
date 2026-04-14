from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import AgentConfig, AudioConfig, WakeWordConfig
from .models import WakeEvent
from .text_utils import contains_wake_phrase, extract_command_after_wake

try:
    from openwakeword.model import Model as OpenWakeWordModel
except Exception:  # pragma: no cover
    OpenWakeWordModel = None


def _extract_best_score(prediction: Any) -> float:
    if prediction is None:
        return 0.0
    if isinstance(prediction, (float, int)):
        return float(prediction)
    if isinstance(prediction, dict):
        best = 0.0
        for value in prediction.values():
            if isinstance(value, (float, int)):
                best = max(best, float(value))
            elif isinstance(value, (list, tuple)) and value:
                tail = value[-1]
                if isinstance(tail, (float, int)):
                    best = max(best, float(tail))
        return best
    return 0.0


class WakeWordDetector:
    def __init__(
        self,
        wakeword_config: WakeWordConfig,
        agent_config: AgentConfig,
        audio_config: AudioConfig,
    ) -> None:
        self.config = wakeword_config
        self.agent_config = agent_config
        self.audio_config = audio_config
        self._cooldown_until = 0.0
        self._consecutive_hits = 0
        self._model = None
        self._backend = "stt"

        requested_openwakeword = wakeword_config.engine.lower() == "openwakeword"
        if requested_openwakeword and OpenWakeWordModel is not None:
            model_path = wakeword_config.custom_model_path.strip()
            if model_path and Path(model_path).exists():
                try:
                    self._model = OpenWakeWordModel(wakeword_models=[model_path])
                    self._backend = "openwakeword"
                except Exception:
                    self._model = None

        if self._backend != "openwakeword" and not wakeword_config.fallback_to_stt:
            self._backend = "disabled"

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def uses_stream_frames(self) -> bool:
        return self._backend == "openwakeword"

    def enter_cooldown(self) -> None:
        self._cooldown_until = time.monotonic() + self.agent_config.wake_cooldown_seconds

    def in_cooldown(self) -> bool:
        return time.monotonic() < self._cooldown_until

    def detect_frame(self, frame_bytes: bytes) -> WakeEvent:
        if self.in_cooldown():
            return WakeEvent(triggered=False)
        if self._backend != "openwakeword" or self._model is None:
            return WakeEvent(triggered=False)

        pcm = np.frombuffer(frame_bytes, dtype=np.int16)
        if pcm.size == 0:
            return WakeEvent(triggered=False)

        try:
            prediction = self._model.predict(pcm)
        except Exception:
            return WakeEvent(triggered=False)

        score = _extract_best_score(prediction)
        if score >= self.config.threshold:
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = 0

        if self._consecutive_hits >= self.config.patience_frames:
            self._consecutive_hits = 0
            self.enter_cooldown()
            return WakeEvent(
                triggered=True,
                inline_command="",
                reason=f"openwakeword(score={score:.3f})",
            )
        return WakeEvent(triggered=False)

    def detect_text(self, text: str) -> WakeEvent:
        if self.in_cooldown():
            return WakeEvent(triggered=False)
        if not text:
            return WakeEvent(triggered=False)
        if not contains_wake_phrase(text, self.agent_config.wake_phrases):
            return WakeEvent(triggered=False)

        inline = extract_command_after_wake(text, self.agent_config.wake_phrases)
        self.enter_cooldown()
        return WakeEvent(triggered=True, inline_command=inline, reason="stt_fallback")

