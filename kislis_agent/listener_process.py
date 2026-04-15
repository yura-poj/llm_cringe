from __future__ import annotations

import multiprocessing as mp
import queue
import time
from dataclasses import dataclass
from typing import Optional

from .audio import MicrophoneStream
from .config import AppConfig
from .models import ListenerEvent
from .stt import SpeechToText
from .text_utils import contains_stop_phrase
from .vad import VoiceActivityDetector
from .wakeword import WakeWordDetector


@dataclass
class CapturedAudio:
    audio: bytes
    partial: str = ""


def _emit(out_queue: mp.Queue, event: ListenerEvent) -> None:
    try:
        out_queue.put_nowait(event)
    except queue.Full:
        try:
            out_queue.get_nowait()
        except Exception:
            pass
        try:
            out_queue.put_nowait(event)
        except Exception:
            pass


def _collect_utterance(
    mic: MicrophoneStream,
    vad: VoiceActivityDetector,
    config: AppConfig,
    max_wait_seconds: float,
) -> Optional[bytes]:
    started = False
    silence_counter = 0
    started_at = time.monotonic()
    raw = bytearray()

    while True:
        if time.monotonic() - started_at > max_wait_seconds and not started:
            return None

        frame = mic.read_frame(timeout_seconds=1.0)
        if frame is None:
            continue

        speech = vad.is_speech(frame)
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

        utterance_seconds = len(raw) / (config.audio.sample_rate_hz * 2)
        if silence_counter >= config.audio.silence_frames:
            return bytes(raw)
        if utterance_seconds >= config.audio.max_utterance_seconds:
            return bytes(raw)


def _capture_command(
    mic: MicrophoneStream,
    vad: VoiceActivityDetector,
    stt: SpeechToText,
    config: AppConfig,
    out_queue: mp.Queue,
    max_wait_seconds: float,
) -> Optional[CapturedAudio]:
    started = False
    silence_counter = 0
    raw = bytearray()
    started_at = time.monotonic()
    next_partial_at = started_at + config.audio.partial_transcribe_interval_seconds
    last_partial = ""

    while True:
        if time.monotonic() - started_at > max_wait_seconds and not started:
            return None

        frame = mic.read_frame(timeout_seconds=1.0)
        if frame is None:
            continue

        speech = vad.is_speech(frame)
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
            next_partial_at = now + config.audio.partial_transcribe_interval_seconds
            partial = stt.try_transcribe_partial(bytes(raw)) or ""
            partial = partial.strip()
            if partial and partial != last_partial:
                last_partial = partial
                _emit(out_queue, ListenerEvent(type="partial", partial=partial))

        utterance_seconds = len(raw) / (config.audio.sample_rate_hz * 2)
        if silence_counter >= config.audio.silence_frames:
            return CapturedAudio(audio=bytes(raw), partial=last_partial)
        if utterance_seconds >= config.audio.max_utterance_seconds:
            return CapturedAudio(audio=bytes(raw), partial=last_partial)


def _wait_for_wake_frame(
    mic: MicrophoneStream,
    wakeword: WakeWordDetector,
    stop_event: mp.Event,
) -> Optional[ListenerEvent]:
    while not stop_event.is_set():
        frame = mic.read_frame(timeout_seconds=1.0)
        if frame is None:
            continue
        event = wakeword.detect_frame(frame)
        if event.triggered:
            return ListenerEvent(type="wake", reason=event.reason)
    return None


def _listener_worker(config: AppConfig, out_queue: mp.Queue, stop_event: mp.Event) -> None:
    try:
        stt = SpeechToText(config.stt)
        vad = VoiceActivityDetector(config.audio)
        wakeword = WakeWordDetector(config.wakeword, config.agent, config.audio)
    except Exception as exc:
        _emit(out_queue, ListenerEvent(type="error", text=f"init failed: {exc}"))
        return

    try:
        with MicrophoneStream(config.audio) as mic:
            # Calibrate on startup.
            _emit(out_queue, ListenerEvent(type="status", text="calibrating"))
            frames: list[bytes] = []
            until = time.monotonic() + config.audio.calibration_seconds
            while time.monotonic() < until and not stop_event.is_set():
                frame = mic.read_frame(timeout_seconds=0.5)
                if frame is not None:
                    frames.append(frame)
            threshold = vad.calibrate(frames)
            _emit(out_queue, ListenerEvent(type="status", text=f"ready threshold={threshold:.1f}"))

            dialogue_until = 0.0
            while not stop_event.is_set():
                now = time.monotonic()
                if now < dialogue_until:
                    remaining = max(0.2, dialogue_until - now)
                    captured = _capture_command(
                        mic=mic,
                        vad=vad,
                        stt=stt,
                        config=config,
                        out_queue=out_queue,
                        max_wait_seconds=min(config.audio.command_listen_seconds, remaining),
                    )
                    if captured is None:
                        if time.monotonic() >= dialogue_until:
                            _emit(out_queue, ListenerEvent(type="dialogue_timeout"))
                        continue
                    text = (stt.try_transcribe_command(captured.audio) or captured.partial).strip()
                    if not text:
                        continue
                    if contains_stop_phrase(text, config.agent.stop_phrases):
                        dialogue_until = 0.0
                        _emit(out_queue, ListenerEvent(type="stop", text=text))
                        continue
                    dialogue_until = time.monotonic() + config.agent.dialogue_continuation_seconds
                    _emit(
                        out_queue,
                        ListenerEvent(type="command", text=text, reason="dialogue_continuation"),
                    )
                    continue

                inline_command = ""
                if wakeword.uses_stream_frames:
                    wake = _wait_for_wake_frame(mic, wakeword, stop_event)
                    if wake is None:
                        break
                    _emit(out_queue, wake)
                else:
                    idle_audio = _collect_utterance(
                        mic=mic,
                        vad=vad,
                        config=config,
                        max_wait_seconds=max(30, config.audio.command_listen_seconds),
                    )
                    if not idle_audio:
                        continue
                    heard = stt.try_transcribe_wake(idle_audio) or ""
                    wake = wakeword.detect_text(heard)
                    if not wake.triggered:
                        continue
                    inline_command = wake.inline_command.strip()
                    _emit(out_queue, ListenerEvent(type="wake", reason=wake.reason, text=heard))

                dialogue_until = time.monotonic() + config.agent.dialogue_continuation_seconds
                _emit(out_queue, ListenerEvent(type="dialogue_started"))

                if inline_command:
                    if contains_stop_phrase(inline_command, config.agent.stop_phrases):
                        dialogue_until = 0.0
                        _emit(out_queue, ListenerEvent(type="stop", text=inline_command))
                    else:
                        _emit(
                            out_queue,
                            ListenerEvent(type="command", text=inline_command, reason="inline"),
                        )
                    continue

                captured = _capture_command(
                    mic=mic,
                    vad=vad,
                    stt=stt,
                    config=config,
                    out_queue=out_queue,
                    max_wait_seconds=config.audio.command_listen_seconds,
                )
                if captured is None:
                    continue
                first_text = (stt.try_transcribe_command(captured.audio) or captured.partial).strip()
                if not first_text:
                    continue
                if contains_stop_phrase(first_text, config.agent.stop_phrases):
                    dialogue_until = 0.0
                    _emit(out_queue, ListenerEvent(type="stop", text=first_text))
                    continue
                _emit(
                    out_queue,
                    ListenerEvent(type="command", text=first_text, reason="after_wake"),
                )
    except Exception as exc:
        _emit(out_queue, ListenerEvent(type="error", text=f"listener runtime failed: {exc}"))


class CommandListenerProcess:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._queue: mp.Queue = mp.Queue(maxsize=300)
        self._stop_event: mp.Event = mp.Event()
        self._proc: Optional[mp.Process] = None

    def start(self) -> None:
        if self._proc and self._proc.is_alive():
            return
        self._proc = mp.Process(
            target=_listener_worker,
            args=(self._config, self._queue, self._stop_event),
            daemon=True,
        )
        self._proc.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._proc and self._proc.is_alive():
            self._proc.join(timeout=3.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)

    def get_event(self, timeout: float = 1.0) -> Optional[ListenerEvent]:
        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
        if isinstance(item, ListenerEvent):
            return item
        if isinstance(item, dict):
            return ListenerEvent(**item)
        return None

