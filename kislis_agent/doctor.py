from __future__ import annotations

import shutil
import sys
from pathlib import Path

import requests

from .config import AppConfig


def run_doctor(config: AppConfig) -> int:
    failures = 0
    print("[doctor] Проверка окружения")

    print(f"- Python: {sys.version.split()[0]}")
    if sys.version_info < (3, 11):
        failures += 1
        print("  FAIL: нужен Python 3.11+")
    else:
        print("  OK")

    print("- Ollama API:")
    try:
        response = requests.get(
            f"{config.ollama.base_url.rstrip('/')}/api/tags",
            timeout=3,
        )
        response.raise_for_status()
        tags = response.json().get("models", [])
        names = {item.get("name", "") for item in tags if isinstance(item, dict)}
        if config.ollama.model not in names:
            print(f"  WARN: модель {config.ollama.model} не найдена в ollama tags")
        else:
            print("  OK")
    except Exception as exc:
        failures += 1
        print(f"  FAIL: {exc}")

    print("- Wake word:")
    if config.wakeword.engine == "openwakeword":
        if not config.wakeword.custom_model_path:
            print("  WARN: openwakeword выбран, но custom_model_path пустой. Будет fallback на STT.")
        elif not Path(config.wakeword.custom_model_path).exists():
            failures += 1
            print("  FAIL: custom_model_path не существует")
        else:
            print("  OK")
    else:
        print("  OK (STT fallback mode)")

    print("- TTS:")
    if not config.tts.enabled:
        print("  INFO: TTS выключен")
    else:
        if config.tts.provider == "system_say":
            say_bin = shutil.which(config.tts.say_binary)
            if not say_bin:
                failures += 1
                print(f"  FAIL: не найден бинарник {config.tts.say_binary}")
            else:
                print("  OK (system_say)")
        elif config.tts.provider == "piper":
            piper_bin = shutil.which(config.tts.piper_binary)
            if not piper_bin:
                failures += 1
                print(f"  FAIL: не найден бинарник {config.tts.piper_binary}")
            elif not Path(config.tts.piper_model_path).exists():
                failures += 1
                print("  FAIL: piper_model_path не существует")
            else:
                print("  OK (piper)")
        else:
            failures += 1
            print(f"  FAIL: неизвестный TTS provider: {config.tts.provider}")

    print("- Directories:")
    Path(config.memory.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
    Path(config.observability.log_file).parent.mkdir(parents=True, exist_ok=True)
    Path(config.observability.metrics_file).parent.mkdir(parents=True, exist_ok=True)
    print("  OK")

    if failures:
        print(f"[doctor] Завершено с ошибками: {failures}")
        return 1
    print("[doctor] Все обязательные проверки пройдены")
    return 0
