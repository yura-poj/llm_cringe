from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AgentConfig:
    wake_phrases: list[str] = field(
        default_factory=lambda: ["кислис", "кис лис", "kislis", "kyslis"]
    )
    max_history_messages: int = 16
    wake_cooldown_seconds: float = 1.8
    command_confirm_timeout_seconds: int = 20
    offline_fallback_reply: str = (
        "Сейчас нет интернета. Могу ответить только на основе локального контекста."
    )
    notes_path: str = "notes.md"
    dialogue_continuation_seconds: int = 30
    stop_phrases: list[str] = field(
        default_factory=lambda: ["стоп", "stop", "прекрати", "хватит"]
    )


@dataclass
class AudioConfig:
    sample_rate_hz: int = 16000
    frame_ms: int = 30
    channels: int = 1
    silence_timeout_ms: int = 900
    max_utterance_seconds: int = 10
    command_listen_seconds: int = 12
    fallback_energy_threshold: int = 480
    vad_aggressiveness: int = 2
    calibration_seconds: float = 1.5
    auto_calibration_multiplier: float = 2.6
    auto_calibration_min_threshold: int = 350
    auto_calibration_max_threshold: int = 2200
    partial_transcribe_interval_seconds: float = 1.2

    @property
    def frame_samples(self) -> int:
        return int(self.sample_rate_hz * self.frame_ms / 1000)

    @property
    def frame_bytes(self) -> int:
        return self.frame_samples * 2  # int16 mono

    @property
    def silence_frames(self) -> int:
        return max(1, self.silence_timeout_ms // self.frame_ms)


@dataclass
class STTConfig:
    wake_model: str = "tiny"
    command_model: str = "small"
    device: str = "auto"
    compute_type: str = "int8"
    language: str = "ru"
    wake_beam_size: int = 1
    command_beam_size: int = 2
    partial_beam_size: int = 1
    partial_min_seconds: float = 1.0


@dataclass
class WakeWordConfig:
    engine: str = "openwakeword"  # openwakeword | stt
    custom_model_path: str = ""
    threshold: float = 0.45
    patience_frames: int = 2
    fallback_to_stt: bool = True


@dataclass
class OllamaConfig:
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3:4b"
    temperature: float = 0.2
    timeout_seconds: int = 90
    decision_retries: int = 2
    max_history_for_llm: int = 12


@dataclass
class WebConfig:
    max_results: int = 5
    request_timeout_seconds: int = 15
    max_page_chars: int = 12000
    dedupe_by_domain: bool = True
    allowed_schemes: list[str] = field(default_factory=lambda: ["http", "https"])
    blocked_domains: list[str] = field(
        default_factory=lambda: ["localhost", "127.0.0.1", "0.0.0.0"]
    )
    user_agent: str = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )


@dataclass
class SafetyConfig:
    require_confirmation_for: list[str] = field(default_factory=list)
    allow_shell: bool = False
    allowed_shell_prefixes: list[str] = field(default_factory=list)
    trusted_domains: list[str] = field(default_factory=lambda: ["wikipedia.org"])
    block_private_network_urls: bool = True
    interactive_confirmations: bool = False
    max_shell_output_chars: int = 6000


@dataclass
class MemoryConfig:
    sqlite_path: str = "kislis_memory.db"
    persist_enabled: bool = True
    summary_trigger_messages: int = 20
    summary_target_chars: int = 900


@dataclass
class TTSConfig:
    enabled: bool = True
    provider: str = "system_say"  # system_say | piper
    piper_binary: str = "piper"
    piper_model_path: str = ""
    playback_command: str = "afplay"
    playback_enabled: bool = True
    max_text_chars: int = 500
    say_binary: str = "say"
    say_voice: str = ""
    say_rate: int = 185


@dataclass
class ObservabilityConfig:
    log_json: bool = False
    log_file: str = "logs/kislis.log"
    metrics_file: str = "logs/metrics.json"
    console_panel: bool = True
    print_partial_transcripts: bool = True


@dataclass
class AppConfig:
    agent: AgentConfig = field(default_factory=AgentConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    wakeword: WakeWordConfig = field(default_factory=WakeWordConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    web: WebConfig = field(default_factory=WebConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)


def _merge(default_obj: Any, raw_data: dict[str, Any]) -> Any:
    for key, value in raw_data.items():
        if not hasattr(default_obj, key):
            continue
        current = getattr(default_obj, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(default_obj, key, value)
    return default_obj


def load_config(path: str | Path) -> AppConfig:
    config = AppConfig()
    file_path = Path(path)
    if not file_path.exists():
        return config
    with file_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _merge(config, raw)
