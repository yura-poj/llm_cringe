from kislis_agent.config import TTSConfig
from kislis_agent.tts import TTSClient


def test_tts_system_say_ready() -> None:
    cfg = TTSConfig(enabled=True, provider="system_say", say_binary="say")
    client = TTSClient(cfg)
    assert client.is_ready() is True

