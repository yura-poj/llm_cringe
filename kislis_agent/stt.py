from __future__ import annotations

from typing import Optional

import numpy as np
from faster_whisper import WhisperModel

from .config import STTConfig


class SpeechToText:
    def __init__(self, config: STTConfig) -> None:
        self.config = config
        self._models: dict[str, WhisperModel] = {}
        # Preload command model to fail fast during startup.
        self._get_model(config.command_model)

    def _get_model(self, model_name: str) -> WhisperModel:
        if model_name in self._models:
            return self._models[model_name]
        try:
            model = WhisperModel(
                model_size_or_path=model_name,
                device=self.config.device,
                compute_type=self.config.compute_type,
            )
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "Не удалось загрузить STT-модель faster-whisper. "
                "Проверь интернет для первой загрузки модели или укажи локальный путь "
                "к уже скачанной модели."
            ) from exc
        self._models[model_name] = model
        return model

    def _transcribe(
        self,
        pcm16_bytes: bytes,
        *,
        model_name: str,
        beam_size: int,
    ) -> str:
        if not pcm16_bytes:
            return ""
        audio = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size == 0:
            return ""
        model = self._get_model(model_name)
        segments, _info = model.transcribe(
            audio,
            language=self.config.language,
            beam_size=beam_size,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        text_chunks = [segment.text.strip() for segment in segments if segment.text.strip()]
        return " ".join(text_chunks).strip()

    def transcribe_wake(self, pcm16_bytes: bytes) -> str:
        return self._transcribe(
            pcm16_bytes,
            model_name=self.config.wake_model,
            beam_size=self.config.wake_beam_size,
        )

    def transcribe_command(self, pcm16_bytes: bytes) -> str:
        return self._transcribe(
            pcm16_bytes,
            model_name=self.config.command_model,
            beam_size=self.config.command_beam_size,
        )

    def transcribe_partial(self, pcm16_bytes: bytes) -> str:
        seconds = len(pcm16_bytes) / (2 * 16000)
        if seconds < self.config.partial_min_seconds:
            return ""
        return self._transcribe(
            pcm16_bytes,
            model_name=self.config.command_model,
            beam_size=self.config.partial_beam_size,
        )

    def try_transcribe_wake(self, pcm16_bytes: bytes) -> Optional[str]:
        try:
            return self.transcribe_wake(pcm16_bytes)
        except Exception:
            return None

    def try_transcribe_command(self, pcm16_bytes: bytes) -> Optional[str]:
        try:
            return self.transcribe_command(pcm16_bytes)
        except Exception:
            return None

    def try_transcribe_partial(self, pcm16_bytes: bytes) -> Optional[str]:
        try:
            return self.transcribe_partial(pcm16_bytes)
        except Exception:
            return None

