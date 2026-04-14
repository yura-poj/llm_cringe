from __future__ import annotations

import json
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path


class Metrics:
    def __init__(self, metrics_path: str = "") -> None:
        self._counters: dict[str, int] = defaultdict(int)
        self._timings: dict[str, list[float]] = defaultdict(list)
        self._path = metrics_path

    def incr(self, name: str, value: int = 1) -> None:
        self._counters[name] += value

    @contextmanager
    def timer(self, name: str):
        started = time.monotonic()
        try:
            yield
        finally:
            elapsed_ms = (time.monotonic() - started) * 1000.0
            self._timings[name].append(elapsed_ms)

    def snapshot(self) -> dict[str, object]:
        timings_stats: dict[str, dict[str, float]] = {}
        for name, values in self._timings.items():
            if not values:
                continue
            timings_stats[name] = {
                "count": float(len(values)),
                "avg_ms": sum(values) / len(values),
                "max_ms": max(values),
                "min_ms": min(values),
            }
        return {"counters": dict(self._counters), "timings": timings_stats}

    def flush(self) -> None:
        if not self._path:
            return
        path = Path(self._path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.snapshot(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

