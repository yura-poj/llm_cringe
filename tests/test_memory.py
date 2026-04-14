from pathlib import Path

from kislis_agent.config import MemoryConfig
from kislis_agent.memory import ConversationMemory


def test_memory_persists_and_loads(tmp_path: Path) -> None:
    db_path = tmp_path / "mem.db"
    cfg = MemoryConfig(sqlite_path=str(db_path), persist_enabled=True, summary_trigger_messages=99)
    memory = ConversationMemory(max_messages=10, memory_config=cfg)
    memory.add_user("hello")
    memory.add_assistant("world")

    loaded = memory.load_recent()
    assert loaded[-2]["content"] == "hello"
    assert loaded[-1]["content"] == "world"


def test_memory_compresses_chunk(tmp_path: Path) -> None:
    db_path = tmp_path / "mem2.db"
    cfg = MemoryConfig(
        sqlite_path=str(db_path),
        persist_enabled=False,
        summary_trigger_messages=4,
        summary_target_chars=120,
    )
    memory = ConversationMemory(max_messages=8, memory_config=cfg)
    memory.add_user("первое сообщение")
    memory.add_assistant("ответ")
    memory.add_user("еще сообщение")
    memory.add_assistant("еще ответ")
    dumped = memory.dump()
    assert any(item["role"] == "system" for item in dumped)

