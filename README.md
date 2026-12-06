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
python scripts\init_db.py
```

## Технический прототип связи UI и движка (временный, Phase 1)

```powershell
streamlit run dashboard\prototype_app.py
```

Кнопка **Launch engine process** открывает отдельное окно с движком. Сигнал — тестовый синус, не ЭКГ.
Прототип заменяется в Phase 7 (движок) и Phase 8 (дашборд).

## Статус реализации

| Фаза | Статус |
|---|---|
| 0. Планирование | утверждена |
| 1. Окружение | выполнена, ожидает подтверждения |
| 2–10 | не начаты |

Нереализованные функции не показываются как работающие.
