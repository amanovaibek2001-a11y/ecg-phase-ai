# ECG-PHASE AI

Исследовательский прототип обнаружения аномалий в одноканальной ЭКГ с использованием
нейросетей и фазового представления сигнала. **Не медицинское изделие**: система сообщает
об отклонениях сигнала, а не ставит диагнозы.

Документация: `docs/` (ARCHITECTURE, METHODOLOGY, TECHNICAL_DECISIONS,
DEVELOPMENT_ROADMAP, RISK_REGISTER).

## Установка (Windows 11, PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# PyTorch ставится отдельно, команду берите на https://pytorch.org/get-started/locally/
# (на машине разработки использовалась сборка CUDA 13.4):
pip install torch --index-url https://download.pytorch.org/whl/cu134

pip install -e ".[dev,gpu-monitoring]"
```

## Проверка окружения

```powershell
python scripts\check_environment.py
pytest
```

## Статус реализации

| Фаза | Статус |
|---|---|
| 0. Планирование | документы подготовлены |
| 1. Окружение | в работе (каркас проекта, проверка окружения) |
| 2–10 | не начаты |

Нереализованные функции не показываются как работающие.
