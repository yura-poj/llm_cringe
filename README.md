# Kislis Local Voice Agent (Ollama)

Локальный голосовой агент с активацией по фразе `Кислис`, ориентированный на запуск на `MacBook M1 16GB`.

## Что реализовано

1. Wake-word слой:
- `openWakeWord` backend (при наличии кастомной модели) + fallback на STT;
- cooldown после срабатывания wake phrase;
- детекция inline-команды в фразе вида `Кислис ...`.
- отдельный процесс `listener`, который занимается захватом аудио и распознаванием.

2. STT:
- split-модели: отдельная для wake-stage и отдельная для команды;
- partial (streaming-like) транскрипты во время записи команды;
- авто-калибровка VAD под шум помещения.

3. LLM и действия:
- строгая JSON-схема решения действия + retry при невалидном выводе;
- действия: `chat`, `web_search`, `web_read`, `shell`, `write_note`, `none`;
- централизованный action-layer с ограничениями и подтверждениями.

4. Интернет и fallback:
- нормализация URL, дедуп результатов, базовые блокировки `localhost/private`;
- summary-контекст + ссылки-источники в финальном ответе;
- fallback-ответ при недоступном интернете.

5. Память:
- краткосрочная память в рантайме;
- долговременная память в SQLite;
- компрессия старой истории в короткую сводку.

6. Наблюдаемость и UX:
- структурные логи в файл;
- latency/counter метрики в JSON;
- статус-панель (`idle/listening/thinking/...`) и partial transcript.
- автономный цикл: сам завершает слушание по паузе и сразу озвучивает ответ.
- после начала диалога слушает без wake word ещё `30` секунд (настраивается).
- знает стоп-слово `Стоп` и завершает активный диалог.

7. Эксплуатация:
- `--doctor` для диагностики окружения;
- `Makefile` (`run`, `doctor`, `test`);
- `launchd` unit для автозапуска на macOS.

## Быстрый старт

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Скачать модель Ollama:

```bash
ollama pull qwen3:4b
```

Проверка окружения:

```bash
python app.py --config config.yaml --doctor
```

Запуск:

```bash
python app.py --config config.yaml
```

Поведение диалога:
- скажи `Кислис ...` для начала;
- после первого ответа можно говорить следующие команды без ключевого слова в течение 30 секунд;
- скажи `Стоп`, чтобы сразу прекратить активный диалог и вернуть режим ожидания wake phrase.

## Optional: openWakeWord backend

Если хочешь отдельный wake-word движок вместо STT wake-stage:

```bash
pip install -r requirements-optional.txt
```

В `config.yaml`:
- `wakeword.engine: openwakeword`
- `wakeword.custom_model_path: /abs/path/to/your_kislis_model.onnx`

Если модель не указана, агент автоматически падает обратно на STT wake fallback.

## Optional: Piper TTS

В `config.yaml`:
- `tts.enabled: true`
- `tts.piper_model_path: /abs/path/to/ru_RU-voice.onnx`

`piper` и `afplay` должны быть доступны в PATH.

## Голос по умолчанию (autonomous)

По умолчанию включен `tts.provider: system_say`, поэтому на macOS агент сразу озвучивает ответы системным голосом `say`.

Параметры:
- `tts.say_voice` — имя голоса (пусто = системный дефолт);
- `tts.say_rate` — скорость речи.

## Make targets

```bash
make run
make doctor
make test
```

## launchd (macOS)

```bash
./scripts/install_launchd.sh
```

Команды управления:

```bash
launchctl unload ~/Library/LaunchAgents/com.kislis.agent.plist
launchctl load ~/Library/LaunchAgents/com.kislis.agent.plist
```

## Тесты

```bash
python -m pytest -q
```

Добавлены unit-тесты и integration-сценарий на prerecorded audio fixtures (`tests/fixtures/*.raw`).

## Основные файлы

- `app.py` — точка входа, `--doctor`.
- `kislis_agent/orchestrator.py` — state machine.
- `kislis_agent/wakeword.py` — openWakeWord + STT fallback.
- `kislis_agent/actions.py` — исполнение действий и безопасность.
- `kislis_agent/memory.py`, `kislis_agent/storage.py` — память и SQLite.
- `kislis_agent/logging_utils.py`, `kislis_agent/metrics.py`, `kislis_agent/ui.py` — observability/UX.
