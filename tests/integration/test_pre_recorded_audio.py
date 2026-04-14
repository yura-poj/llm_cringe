from pathlib import Path

from kislis_agent.config import AudioConfig, WakeWordConfig, AgentConfig
from kislis_agent.vad import VoiceActivityDetector
from kislis_agent.wakeword import WakeWordDetector


def _split_frames(raw: bytes, frame_bytes: int) -> list[bytes]:
    return [raw[i : i + frame_bytes] for i in range(0, len(raw), frame_bytes) if len(raw[i : i + frame_bytes]) == frame_bytes]


def test_pre_recorded_audio_vad_calibration() -> None:
    cfg = AudioConfig()
    silence_path = Path("tests/fixtures/silence.raw")
    speech_path = Path("tests/fixtures/speech_like.raw")
    silence_frames = _split_frames(silence_path.read_bytes(), cfg.frame_bytes)
    speech_frames = _split_frames(speech_path.read_bytes(), cfg.frame_bytes)

    vad = VoiceActivityDetector(cfg)
    threshold = vad.calibrate(silence_frames[:30])
    assert threshold >= cfg.auto_calibration_min_threshold
    assert not vad.is_speech(silence_frames[0])
    assert vad.is_speech(speech_frames[0])


def test_wakeword_text_fallback_scenario() -> None:
    detector = WakeWordDetector(WakeWordConfig(engine="stt"), AgentConfig(), AudioConfig())
    event = detector.detect_text("кислис открой новости")
    assert event.triggered
    assert "открой" in event.inline_command

