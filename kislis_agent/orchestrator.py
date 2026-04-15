from __future__ import annotations

import logging

from .actions import ActionExecutor
from .config import AppConfig
from .listener_process import CommandListenerProcess
from .llm import OllamaClient
from .logging_utils import log_event
from .memory import ConversationMemory
from .metrics import Metrics
from .models import ListenerEvent
from .safety import SafetyPolicy
from .tools.web import WebTools
from .tts import TTSClient
from .ui import ConsolePanel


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
        self.listener = CommandListenerProcess(config)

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

    def _handle_listener_event(self, event: ListenerEvent) -> None:
        if event.type == "status":
            self.panel.info(f"[listener] {event.text}")
            if "ready" in event.text:
                self.panel.state("idle")
            return

        if event.type == "partial":
            self.panel.partial(event.partial or event.text)
            return

        if event.type == "wake":
            self.metrics.incr("wake_hits")
            self.panel.info(f"[listener] wake detected ({event.reason})")
            self.panel.state("listening_command")
            log_event(
                self.logger,
                event="wake_detected",
                message=f"wake detected via {event.reason}",
                reason=event.reason,
            )
            return

        if event.type == "dialogue_started":
            self.panel.state("dialogue_active")
            return

        if event.type == "dialogue_timeout":
            self.panel.state("idle")
            self.panel.info("[listener] Диалоговое окно истекло, возвращаюсь в режим wake.")
            return

        if event.type == "stop":
            self.metrics.incr("stop_word_hits")
            self.panel.state("idle")
            self.panel.info("[agent] Остановил активный диалог по стоп-слову.")
            self.tts.speak("Остановил диалог.")
            log_event(
                self.logger,
                event="dialogue_stopped",
                message="dialogue stopped by stop-word",
                transcript=event.text,
            )
            return

        if event.type == "command":
            self.panel.state("thinking")
            self._handle_single_command(event.text)
            self.panel.state("dialogue_active")
            return

        if event.type == "error":
            self.metrics.incr("errors")
            self.panel.info(f"[listener] Ошибка: {event.text}")
            log_event(
                self.logger,
                event="listener_error",
                message=f"listener error: {event.text}",
            )
            if event.text.startswith("init failed:"):
                raise RuntimeError(event.text)
            return

    def run_forever(self) -> None:
        self.panel.info("[agent] Готов. Слушание команд вынесено в отдельный процесс.")
        self.panel.info(
            f"[agent] После wake продолжаю диалог без ключевого слова "
            f"{self.config.agent.dialogue_continuation_seconds} секунд."
        )
        self.panel.info(
            f"[agent] Стоп-слова: {', '.join(self.config.agent.stop_phrases)}"
        )
        log_event(
            self.logger,
            event="agent_started",
            message="agent started",
            session_id=self.memory.session_id,
        )

        self.listener.start()
        try:
            while True:
                event = self.listener.get_event(timeout=1.0)
                if event is None:
                    continue
                self._handle_listener_event(event)
                self.metrics.flush()
        finally:
            self.listener.stop()
