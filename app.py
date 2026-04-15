from __future__ import annotations

import argparse
import sys

from kislis_agent.config import load_config
from kislis_agent.doctor import run_doctor
from kislis_agent.logging_utils import build_logger
from kislis_agent.metrics import Metrics
from kislis_agent.orchestrator import KislisOrchestrator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local wake-word voice agent")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML config file (default: config.yaml)",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Run environment checks and exit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    if args.doctor:
        return run_doctor(config)

    logger = build_logger(config.observability)
    metrics = Metrics(config.observability.metrics_file)
    try:
        orchestrator = KislisOrchestrator(config, logger=logger, metrics=metrics)
    except Exception as exc:
        print(f"[agent] Ошибка инициализации: {exc}")
        return 1
    try:
        orchestrator.run_forever()
    except KeyboardInterrupt:
        print("\n[agent] Остановлен пользователем.")
    except Exception as exc:
        print(f"\n[agent] Остановка из-за ошибки: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
