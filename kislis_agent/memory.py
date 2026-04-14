from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone

from .config import MemoryConfig
from .storage import SQLiteMemoryStore


@dataclass
class ConversationSummary:
    text: str


class ConversationMemory:
    def __init__(
        self,
        max_messages: int = 16,
        memory_config: MemoryConfig | None = None,
    ) -> None:
        self._messages = deque(maxlen=max_messages)
        self._config = memory_config or MemoryConfig()
        self._session_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self._store = (
            SQLiteMemoryStore(self._config.sqlite_path)
            if self._config.persist_enabled
            else None
        )

    @property
    def session_id(self) -> str:
        return self._session_id

    def add(self, role: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self._messages.append({"role": role, "content": text})
        if self._store is not None:
            self._store.append(self._session_id, role, text)
        self._maybe_compress()

    def add_user(self, text: str) -> None:
        self.add("user", text)

    def add_assistant(self, text: str) -> None:
        self.add("assistant", text)

    def dump(self) -> list[dict[str, str]]:
        return list(self._messages)

    def load_recent(self, limit: int | None = None) -> list[dict[str, str]]:
        if self._store is None:
            return self.dump()
        return self._store.fetch_recent(
            self._session_id,
            limit=limit or max(self._config.summary_trigger_messages, 50),
        )

    def _maybe_compress(self) -> None:
        trigger = self._config.summary_trigger_messages
        if trigger <= 0 or len(self._messages) < trigger:
            return

        compress_count = max(4, len(self._messages) // 2)
        chunk: list[dict[str, str]] = []
        while len(chunk) < compress_count and self._messages:
            chunk.append(self._messages.popleft())

        summary_text = self._compress_chunk(chunk, self._config.summary_target_chars)
        self._messages.appendleft({"role": "system", "content": summary_text})
        if self._store is not None:
            self._store.append(self._session_id, "system", summary_text)

    @staticmethod
    def _compress_chunk(messages: list[dict[str, str]], max_chars: int) -> str:
        if not messages:
            return "Краткая сводка истории: (пусто)."

        lines: list[str] = ["Краткая сводка прошлых сообщений:"]
        for item in messages:
            role = item.get("role", "unknown")
            content = item.get("content", "").replace("\n", " ").strip()
            if not content:
                continue
            prefix = "U" if role == "user" else "A" if role == "assistant" else "S"
            lines.append(f"- {prefix}: {content[:140]}")
            if sum(len(line) + 1 for line in lines) >= max_chars:
                break
        out = "\n".join(lines)
        return out[:max_chars].rstrip()

