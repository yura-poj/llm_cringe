from __future__ import annotations

from datetime import datetime


class ConsolePanel:
    def __init__(self, enabled: bool = True, print_partials: bool = True) -> None:
        self.enabled = enabled
        self.print_partials = print_partials
        self._last_state = ""
        self._last_partial = ""

    def _stamp(self) -> str:
        return datetime.now().strftime("%H:%M:%S")

    def state(self, value: str) -> None:
        if not self.enabled:
            return
        if value == self._last_state:
            return
        self._last_state = value
        print(f"[{self._stamp()}] [state] {value}")

    def info(self, message: str) -> None:
        if not self.enabled:
            return
        print(f"[{self._stamp()}] {message}")

    def partial(self, text: str) -> None:
        if not self.enabled or not self.print_partials:
            return
        text = text.strip()
        if not text or text == self._last_partial:
            return
        self._last_partial = text
        print(f"[{self._stamp()}] [partial] {text}")

