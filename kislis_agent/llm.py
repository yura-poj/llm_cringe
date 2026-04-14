from __future__ import annotations

import json
from typing import Any

import requests

from .config import OllamaConfig
from .models import ActionDecision

ALLOWED_ACTIONS = {"chat", "web_search", "web_read", "shell", "write_note", "none"}


def _try_parse_json_object(text: str) -> dict[str, Any] | None:
    candidate = text.strip()
    if not candidate:
        return None
    try:
        loaded = json.loads(candidate)
        return loaded if isinstance(loaded, dict) else None
    except json.JSONDecodeError:
        pass

    left = candidate.find("{")
    right = candidate.rfind("}")
    if left >= 0 and right > left:
        fragment = candidate[left : right + 1]
        try:
            loaded = json.loads(fragment)
            return loaded if isinstance(loaded, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _validate_decision(payload: dict[str, Any]) -> ActionDecision | None:
    if not isinstance(payload, dict):
        return None
    action = str(payload.get("action", "")).strip().lower()
    if action not in ALLOWED_ACTIONS:
        return None
    arguments = payload.get("arguments", {})
    if not isinstance(arguments, dict):
        return None
    reply = str(payload.get("reply", "")).strip()
    confidence_raw = payload.get("confidence", 0.0)
    try:
        confidence = float(confidence_raw)
    except Exception:
        confidence = 0.0
    confidence = max(0.0, min(confidence, 1.0))
    risky = bool(payload.get("risky", action in {"shell", "write_note"}))
    return ActionDecision(
        action=action,
        arguments=arguments,
        reply=reply,
        confidence=confidence,
        risky=risky,
    )


class OllamaClient:
    def __init__(self, config: OllamaConfig) -> None:
        self.config = config
        self.chat_url = f"{config.base_url.rstrip('/')}/api/chat"

    def _chat(self, messages: list[dict[str, str]], format_json: bool = False) -> str:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.config.temperature},
        }
        if format_json:
            payload["format"] = "json"
        response = requests.post(
            self.chat_url,
            json=payload,
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("message", {}).get("content", "").strip()

    def decide_action(
        self, user_text: str, history: list[dict[str, str]]
    ) -> ActionDecision:
        system_prompt = (
            "Ты локальный голосовой агент. Верни РОВНО один JSON-объект.\n"
            "Доступные действия: chat, web_search, web_read, shell, write_note, none.\n"
            "Схема:\n"
            '{'
            '"action":"...",'
            '"arguments":{"query":"","url":"","command":"","note":""},'
            '"reply":"краткий текст для пользователя",'
            '"confidence":0.0,'
            '"risky":false'
            "}\n"
            "Правила:\n"
            "- web_search: когда нужен интернет-поиск (arguments.query).\n"
            "- web_read: когда нужен конкретный URL (arguments.url).\n"
            "- shell: только если пользователь явно просит выполнить команду.\n"
            "- write_note: если нужно записать заметку.\n"
            "- chat: обычный ответ без инструментов.\n"
            "reply заполняй всегда."
        )

        base_messages = [{"role": "system", "content": system_prompt}, *history[-self.config.max_history_for_llm :]]
        base_messages.append({"role": "user", "content": user_text})
        retries = max(0, self.config.decision_retries)
        messages = list(base_messages)

        for _attempt in range(retries + 1):
            raw = self._chat(messages, format_json=True)
            parsed = _try_parse_json_object(raw)
            if parsed is not None:
                decision = _validate_decision(parsed)
                if decision is not None:
                    return decision
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Ответ не прошел валидацию. Верни строго один валидный JSON "
                        "по заданной схеме, без markdown и без пояснений."
                    ),
                }
            )

        # Last-resort fallback to plain chat reply.
        fallback = self._chat(base_messages, format_json=False)
        return ActionDecision(action="chat", arguments={}, reply=fallback or "Не понял команду.")

    def respond_with_context(
        self,
        user_text: str,
        history: list[dict[str, str]],
        context: str,
    ) -> str:
        system_prompt = (
            "Ты помощник. Дай краткий, точный ответ на русском.\n"
            "Используй контекст инструментов ниже как источник фактов.\n"
            "Если данных недостаточно, явно так и скажи."
        )
        messages = [{"role": "system", "content": system_prompt}, *history[-self.config.max_history_for_llm :]]
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Запрос пользователя:\n{user_text}\n\n"
                    f"Контекст инструментов:\n{context}\n\n"
                    "Сформулируй финальный ответ."
                ),
            }
        )
        raw = self._chat(messages, format_json=False)
        return raw.strip()

