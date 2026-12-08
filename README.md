# ECG-PHASE AI

Исследовательский прототип обнаружения аномалий в одноканальной ЭКГ с использованием
нейросетей и фазового представления сигнала. **Не медицинское изделие**: система сообщает
об отклонениях сигнала, а не ставит диагнозы.

Документация: `docs/` (ARCHITECTURE, METHODOLOGY, TECHNICAL_DECISIONS,
DEVELOPMENT_ROADMAP, RISK_REGISTER, DATA_DICTIONARY).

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

## Синтетические данные (Phase 2)

```powershell
python scripts\plot_ecg.py                      # график нормальной ЭКГ
python scripts\plot_anomalies.py                # графики событий патологии
python scripts\plot_anomalies.py --artifacts 3  # графики артефактов
python scripts\generate_dataset.py              # набор по configs\dataset.yaml
python scripts\inspect_dataset.py data\generated\synthetic_v1
```

Синтетические аномалии стилизованные и не являются клиническими определениями. Формат файлов — `docs/DATA_DICTIONARY.md`.

## Статус реализации

| Фаза | Статус |
|---|---|
| 0. Планирование | утверждена |
| 1. Окружение | утверждена |
| 2. Генератор ЭКГ | выполнена, ожидает подтверждения |
| 3–10 | не начаты |

Нереализованные функции не показываются как работающие.
