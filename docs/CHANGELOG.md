# CHANGELOG

## Unreleased (Phase 1, в работе)
- Окружение: Python 3.11.9, PyTorch с CUDA, библиотеки из requirements.txt.
- Каркас проекта (структура каталогов, пакет `ecg_phase_ai`, `pyproject.toml`, `.gitignore`).
- Проверка окружения: `scripts/check_environment.py`, `tests/unit/test_environment.py`.
- Конфигурация (шаг 1.3): `ecg_phase_ai.config` (dataclass-валидация, загрузка YAML, пользовательские переопределения),
  файлы `configs/{system,signal,streaming,storage,ui}.yaml`, `scripts/show_config.py`, `tests/unit/test_config.py`.
- Хранилище (шаг 1.4): `ecg_phase_ai.storage` (схема SQLite версии 1, WAL, очередь команд UI -> движок, снимок live_state),
  `ecg_phase_ai.utils.utc_now_iso`, `scripts/init_db.py`, `tests/unit/test_storage.py`.
- Технический прототип связи UI <-> движок (шаг 1.5, TD-17): `scripts/prototype_engine.py`, `dashboard/prototype_app.py`,
  `ecg_phase_ai.streaming._prototype` (ВРЕМЕННЫЙ, тестовый синус, не ЭКГ), `resolve_database_path`, интеграционные тесты.
