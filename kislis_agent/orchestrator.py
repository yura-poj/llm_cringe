from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

from .actions import ActionExecutor
from .audio import MicrophoneStream
from .config import AppConfig
from .llm import OllamaClient
from .logging_utils import log_event
from .memory import ConversationMemory
from .metrics import Metrics
from .safety import SafetyPolicy
from .stt import SpeechToText
from .tools.web import WebTools
from .tts import TTSClient
from .ui import ConsolePanel
from .vad import VoiceActivityDetector
from .wakeword import WakeWordDetector


@dataclass
class CapturedCommand:
    audio: bytes
    partial: str = ""


class KislisOrchestrator:
    def __init__(
        self,
        config: AppConfig,
        logger: logging.Logger,
        metrics: Metrics,
    ) -> None:
        self.config = config
        self.logger = logger
        self.metrics = metrics

        self.memory = ConversationMemory(
            max_messages=config.agent.max_history_messages,
            memory_config=config.memory,
        )
        self.stt = SpeechToText(config.stt)
        self.vad = VoiceActivityDetector(config.audio)
        self.wakeword = WakeWordDetector(config.wakeword, config.agent, config.audio)
        self.llm = OllamaClient(config.ollama)
        self.web = WebTools(config.web)
        self.safety = SafetyPolicy(config.safety, config.agent)
        self.executor = ActionExecutor(
            llm=self.llm,
            web=self.web,
            safety=self.safety,
            agent_config=config.agent,
            safety_config=config.safety,
        )
        self.tts = TTSClient(config.tts)
        self.panel = ConsolePanel(
            enabled=config.observability.console_panel,
            print_partials=config.observability.print_partial_transcripts,
        )

    def _calibrate_noise(self, mic: MicrophoneStream) -> None:
        self.panel.state("calibrating")
        frames: list[bytes] = []
        until = time.monotonic() + self.config.audio.calibration_seconds
        while time.monotonic() < until:
            frame = mic.read_frame(timeout_seconds=0.5)
            if frame is not None:
                frames.append(frame)
        threshold = self.vad.calibrate(frames)
        self.panel.info(f"[agent] VAD threshold={threshold:.1f}")
        log_event(
            self.logger,
            event="vad_calibrated",
            message=f"vad calibrated threshold={threshold:.1f}",
            threshold=threshold,
        )

    def _collect_utterance(self, mic: MicrophoneStream, max_seconds: float) -> Optional[bytes]:
        started = False
        silence_counter = 0
        started_at = time.monotonic()
        raw = bytearray()

        while True:
            if time.monotonic() - started_at > max_seconds and not started:
                return None

            frame = mic.read_frame(timeout_seconds=1.0)
            if frame is None:
                continue

            speech = self.vad.is_speech(frame)
            if not started:
                if speech:
                    started = True
                    raw.extend(frame)
                continue

            raw.extend(frame)
            if speech:
                silence_counter = 0
            else:
                silence_counter += 1

            utterance_seconds = len(raw) / (self.config.audio.sample_rate_hz * 2)
            if silence_counter >= self.config.audio.silence_frames:
                return bytes(raw)
            if utterance_seconds >= self.config.audio.max_utterance_seconds:
                return bytes(raw)

    def _wait_for_wake_frame_mode(self, mic: MicrophoneStream) -> None:
        self.panel.state("idle")
        while True:
            frame = mic.read_frame(timeout_seconds=1.0)
            if frame is None:
                continue
            event = self.wakeword.detect_frame(frame)
            if event.triggered:
                self.metrics.incr("wake_hits")
                log_event(
                    self.logger,
                    event="wake_detected",
                    message=f"wake detected via {event.reason}",
                    reason=event.reason,
                )
                return

    def _wait_for_wake_stt_mode(self, mic: MicrophoneStream) -> str:
        self.panel.state("idle")
        while True:
            idle_audio = self._collect_utterance(
                mic=mic,
                max_seconds=max(30, self.config.audio.command_listen_seconds),
            )
            if not idle_audio:
                continue

            with self.metrics.timer("stt_wake_ms"):
                heard = self.stt.try_transcribe_wake(idle_audio)
            if not heard:
                continue
            event = self.wakeword.detect_text(heard)
            if not event.triggered:
                continue

            self.metrics.incr("wake_hits")
            log_event(
                self.logger,
                event="wake_detected",
                message=f"wake detected via {event.reason}",
                reason=event.reason,
                transcript=heard,
            )
            return event.inline_command

    def _capture_command_audio(self, mic: MicrophoneStream) -> Optional[CapturedCommand]:
        self.panel.state("listening_command")
        started = False
        silence_counter = 0
        raw = bytearray()
        started_at = time.monotonic()
        next_partial_at = started_at + self.config.audio.partial_transcribe_interval_seconds
        last_partial = ""

        while True:
            if time.monotonic() - started_at > self.config.audio.command_listen_seconds and not started:
                return None

            frame = mic.read_frame(timeout_seconds=1.0)
            if frame is None:
                continue

            speech = self.vad.is_speech(frame)
            if not started:
                if speech:
                    started = True
                    raw.extend(frame)
                continue

            raw.extend(frame)
            if speech:
                silence_counter = 0
            else:
                silence_counter += 1

            now = time.monotonic()
            if now >= next_partial_at:
                next_partial_at = now + self.config.audio.partial_transcribe_interval_seconds
                partial = self.stt.try_transcribe_partial(bytes(raw)) or ""
                if partial and partial != last_partial:
                    self.panel.partial(partial)
                    last_partial = partial

            utterance_seconds = len(raw) / (self.config.audio.sample_rate_hz * 2)
            if silence_counter >= self.config.audio.silence_frames:
                return CapturedCommand(audio=bytes(raw), partial=last_partial)
            if utterance_seconds >= self.config.audio.max_utterance_seconds:
                return CapturedCommand(audio=bytes(raw), partial=last_partial)

    def _handle_single_command(self, user_command: str) -> str:
        user_command = user_command.strip()
        if not user_command:
            return "Пустая команда."

        self.panel.info(f"[you] {user_command}")
        history = self.memory.dump()

        with self.metrics.timer("llm_decide_ms"):
            decision = self.llm.decide_action(user_command, history)

        self.metrics.incr(f"action_{decision.action}")
        with self.metrics.timer("action_exec_ms"):
            result = self.executor.execute(decision, user_command, history)
        reply = result.text
        if result.citations:
            citations_text = "\n".join(f"Источник: {url}" for url in result.citations[:5])
            reply = f"{reply}\n\n{citations_text}"

        self.memory.add_user(user_command)
        self.memory.add_assistant(reply)
        self.panel.info(f"[agent] {reply}")
        self.tts.speak(reply)

        log_event(
            self.logger,
            event="command_done",
            message="command processed",
            action=decision.action,
            confidence=decision.confidence,
            offline=result.offline,
        )
        return reply

    def run_forever(self) -> None:
        backend = self.wakeword.backend
        self.panel.info(f"[agent] Готов. Wake backend: {backend}. Фраза: Кислис")
        log_event(
            self.logger,
            event="agent_started",
            message="agent started",
            wake_backend=backend,
            session_id=self.memory.session_id,
        )

        with MicrophoneStream(self.config.audio) as mic:
            self._calibrate_noise(mic)
            while True:
                try:
                    inline_command = ""
                    if self.wakeword.uses_stream_frames:
                        self._wait_for_wake_frame_mode(mic)
                    else:
                        inline_command = self._wait_for_wake_stt_mode(mic)

                    if inline_command:
                        user_command = inline_command
                    else:
                        captured = self._capture_command_audio(mic)
                        if not captured:
                            self.panel.info("[agent] Не услышал команду после wake word.")
                            self.metrics.incr("empty_after_wake")
                            continue
                        with self.metrics.timer("stt_command_ms"):
                            user_command = self.stt.try_transcribe_command(captured.audio) or ""
                        if not user_command and captured.partial:
                            user_command = captured.partial

                    self.panel.state("thinking")
                    self._handle_single_command(user_command)
                    self.panel.state("idle")
                    self.metrics.flush()
                except KeyboardInterrupt:
                    raise
                except Exception as exc:  # pragma: no cover
                    self.metrics.incr("errors")
                    self.panel.info(f"[agent] Ошибка цикла: {exc}")
                    log_event(
                        self.logger,
                        event="runtime_error",
                        message=f"runtime error: {exc}",
                    )
                    self.panel.state("idle")
                    self.metrics.flush()

