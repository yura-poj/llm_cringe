from __future__ import annotations

import subprocess
from pathlib import Path

from .config import AgentConfig, SafetyConfig
from .llm import OllamaClient
from .models import ActionDecision, ActionResult
from .safety import SafetyPolicy
from .tools.web import WebTools


class ActionExecutor:
    def __init__(
        self,
        *,
        llm: OllamaClient,
        web: WebTools,
        safety: SafetyPolicy,
        agent_config: AgentConfig,
        safety_config: SafetyConfig,
    ) -> None:
        self.llm = llm
        self.web = web
        self.safety = safety
        self.agent_config = agent_config
        self.safety_config = safety_config

    def execute(
        self,
        decision: ActionDecision,
        user_command: str,
        history: list[dict[str, str]],
    ) -> ActionResult:
        action = decision.action

        if action == "web_search":
            query = str(decision.arguments.get("query") or user_command).strip()
            bundle = self.web.search(query)
            context, citations = self.web.search_to_context(bundle)
            if bundle.offline:
                reply = self.agent_config.offline_fallback_reply
                if decision.reply:
                    reply = f"{reply}\n{decision.reply}"
                return ActionResult(text=reply, citations=[], offline=True)
            text = self.llm.respond_with_context(user_command, history, context)
            return ActionResult(text=text, citations=citations)

        if action == "web_read":
            url = str(decision.arguments.get("url", "")).strip()
            if not url:
                return ActionResult(text="Не получил URL для чтения.")
            safety_decision = self.safety.check_url(url)
            if not safety_decision.allowed:
                return ActionResult(text=f"Доступ к URL отклонен: {safety_decision.reason}")
            if safety_decision.requires_confirmation:
                ok = self.safety.ask_confirmation(
                    f"Подтвердить чтение внешнего URL?\nURL: {url}"
                )
                if not ok:
                    return ActionResult(text="Действие отменено пользователем.")
            try:
                page_text = self.web.read_url(url)
            except Exception as exc:
                return ActionResult(text=f"Не удалось прочитать страницу: {exc}", offline=True)
            text = self.llm.respond_with_context(
                user_command,
                history,
                f"URL: {url}\n\n{page_text}",
            )
            return ActionResult(text=text, citations=[url])

        if action == "shell":
            command = str(decision.arguments.get("command", "")).strip()
            safety_decision = self.safety.check_shell(command)
            if not safety_decision.allowed:
                return ActionResult(text=f"Shell-действие отклонено: {safety_decision.reason}")
            if safety_decision.requires_confirmation:
                ok = self.safety.ask_confirmation(
                    f"Подтвердить запуск shell-команды?\n{command}"
                )
                if not ok:
                    return ActionResult(text="Команда отменена пользователем.")
            result = subprocess.run(
                command,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30,
            )
            output = (result.stdout or "").strip()
            if len(output) > self.safety_config.max_shell_output_chars:
                output = output[: self.safety_config.max_shell_output_chars] + "\n...[truncated]"
            text = output or "Команда выполнена без вывода."
            return ActionResult(text=text)

        if action == "write_note":
            safety_decision = self.safety.check_write_note()
            if safety_decision.requires_confirmation:
                ok = self.safety.ask_confirmation(
                    f"Подтвердить запись заметки в {self.agent_config.notes_path}?"
                )
                if not ok:
                    return ActionResult(text="Запись заметки отменена.")
            note = str(decision.arguments.get("note") or user_command).strip()
            if not note:
                return ActionResult(text="Пустая заметка, запись пропущена.")
            notes_path = Path(self.agent_config.notes_path)
            notes_path.parent.mkdir(parents=True, exist_ok=True)
            with notes_path.open("a", encoding="utf-8") as fh:
                fh.write(f"- {note}\n")
            return ActionResult(text=f"Заметка сохранена в {notes_path}.")

        if decision.reply:
            return ActionResult(text=decision.reply)
        return ActionResult(text="Готово.")

