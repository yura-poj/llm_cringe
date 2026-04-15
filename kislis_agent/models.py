from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ActionDecision:
    action: str
    arguments: dict[str, Any] = field(default_factory=dict)
    reply: str = ""
    confidence: float = 0.0
    risky: bool = False


@dataclass
class ActionResult:
    text: str
    citations: list[str] = field(default_factory=list)
    offline: bool = False


@dataclass
class WakeEvent:
    triggered: bool
    inline_command: str = ""
    reason: str = ""


@dataclass
class ListenerEvent:
    type: str
    text: str = ""
    reason: str = ""
    partial: str = ""
