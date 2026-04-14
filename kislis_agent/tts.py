from __future__ import annotations

import shlex
import subprocess
import tempfile
from pathlib import Path
import shutil

from .config import TTSConfig


class TTSClient:
    def __init__(self, config: TTSConfig) -> None:
        self.config = config

    def is_ready(self) -> bool:
        if not self.config.enabled:
            return False
        if self.config.provider == "system_say":
            return shutil.which(self.config.say_binary) is not None
        if self.config.provider == "piper":
            if not self.config.piper_model_path:
                return False
            return Path(self.config.piper_model_path).exists()
        return False

    def speak(self, text: str) -> bool:
        if not self.is_ready():
            return False
        text = text.strip()[: self.config.max_text_chars]
        if not text:
            return False

        if self.config.provider == "system_say":
            cmd = [self.config.say_binary, "-r", str(self.config.say_rate)]
            if self.config.say_voice.strip():
                cmd.extend(["-v", self.config.say_voice.strip()])
            cmd.append(text)
            try:
                subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            except Exception:
                return False
            return True

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
            wav_path = wav_file.name

        cmd = [
            self.config.piper_binary,
            "--model",
            self.config.piper_model_path,
            "--output_file",
            wav_path,
        ]
        try:
            subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            if self.config.playback_enabled:
                playback_cmd = shlex.split(self.config.playback_command) + [wav_path]
                subprocess.run(
                    playback_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
        except Exception:
            return False
        return True
