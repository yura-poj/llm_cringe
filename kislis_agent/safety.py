from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from urllib.parse import urlparse

from .config import AgentConfig, SafetyConfig


@dataclass
class SafetyDecision:
    allowed: bool
    reason: str = ""
    requires_confirmation: bool = False


class SafetyPolicy:
    def __init__(self, safety_config: SafetyConfig, agent_config: AgentConfig) -> None:
        self.config = safety_config
        self.agent_config = agent_config

    def check_shell(self, command: str) -> SafetyDecision:
        if not self.config.allow_shell:
            return SafetyDecision(False, "Shell-действия выключены конфигом.")
        command = command.strip()
        if not command:
            return SafetyDecision(False, "Пустая shell-команда.")
        allowed_prefixes = [p.strip() for p in self.config.allowed_shell_prefixes if p.strip()]
        if allowed_prefixes and not any(command.startswith(p) for p in allowed_prefixes):
            return SafetyDecision(False, "Команда не входит в разрешенные префиксы.")
        requires = "shell" in set(self.config.require_confirmation_for)
        return SafetyDecision(True, requires_confirmation=requires)

    def check_url(self, url: str) -> SafetyDecision:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if not host:
            return SafetyDecision(False, "Некорректный URL.")
        if self.config.block_private_network_urls:
            if host in {"localhost", "127.0.0.1", "0.0.0.0"}:
                return SafetyDecision(False, "Локальные адреса запрещены политикой.")
            try:
                ip = ipaddress.ip_address(host)
                if ip.is_private or ip.is_loopback or ip.is_link_local:
                    return SafetyDecision(False, "Private/loopback IP запрещен политикой.")
            except ValueError:
                pass

        trusted = any(host == dom or host.endswith(f".{dom}") for dom in self.config.trusted_domains)
        requires = (not trusted) and (
            "web_read_external" in set(self.config.require_confirmation_for)
        )
        return SafetyDecision(True, requires_confirmation=requires)

    def check_write_note(self) -> SafetyDecision:
        requires = "write_note" in set(self.config.require_confirmation_for)
        return SafetyDecision(True, requires_confirmation=requires)

    def ask_confirmation(self, prompt: str) -> bool:
        if not self.config.interactive_confirmations:
            return False
        print(prompt)
        print("Подтвердите действием: yes / no")
        try:
            answer = input("> ").strip().lower()
        except Exception:
            return False
        return answer in {"yes", "y", "да", "д"}

