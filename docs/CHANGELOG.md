# CHANGELOG

## Unreleased (Phase 1, в работе)
- Окружение: Python 3.11.9, PyTorch с CUDA, библиотеки из requirements.txt.
- Каркас проекта (структура каталогов, пакет `ecg_phase_ai`, `pyproject.toml`, `.gitignore`).
- Проверка окружения: `scripts/check_environment.py`, `tests/unit/test_environment.py`.
- Конфигурация (шаг 1.3): `ecg_phase_ai.config` (dataclass-валидация, загрузка YAML, пользовательские переопределения),
  файлы `configs/{system,signal,streaming,storage,ui}.yaml`, `scripts/show_config.py`, `tests/unit/test_config.py`.
