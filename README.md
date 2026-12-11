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

## Предобработка (Phase 3, шаги 3.1–3.2)

```powershell
python scripts\plot_preprocessing.py            # отклик фильтров, фильтрация, флаги качества
python scripts\generate_dataset.py --out data\generated\quality_eval --counts normal=20 mild=6 moderate=6 severe=6 noise_artifacts=60 --seed 123
python scripts\evaluate_quality.py data\generated\quality_eval   # доли найденных артефактов по train и val
```

## Детектор R-пиков (Phase 3, шаг 3.3)

```powershell
python scripts\plot_rpeaks.py                                   # три записи: норма, преждевременный удар, шум
python scripts\evaluate_rpeaks.py data\generated\quality_eval   # Se и PPV по train и val, допуск 50 мс
```

## MIT-BIH (Phase 3, шаги 3.4–3.5)

```powershell
python scripts\inspect_mitbih.py                    # скачать базу (недостающие файлы) и показать сводку
python scripts\build_mitbih_protocol.py             # исключённые записи и разбиение train/val/test по записям
python scripts\evaluate_rpeaks_mitbih.py            # детектор против аннотаций и против wfdb xqrs_detect (train и val)
python scripts\diagnose_rpeaks_mitbih.py            # причины ошибок на худших train-записях + картинка
python scripts\sweep_rpeak_localization.py          # сравнение способов определения положения R (только train)
```

## Циклы и конвейер (Phase 3, шаг 3.6, поставка D1)

Код: `ecg_phase_ai.cycle_analysis.CycleBuilder` (циклы и RR по R-пикам) и `ecg_phase_ai.pipeline.Pipeline` (фильтры → качество → R-пики → циклы по кускам сигнала). Отдельного скрипта нет; проверка — тесты `tests\unit\test_cycles.py` и `tests\unit\test_pipeline.py`.

## Статистики R-пиков для проверок качества (Phase 3, шаг 3.6, поставка D2)

```powershell
python scripts\measure_rpeak_quality.py --synthetic data\generated\quality_eval   # только измерения, порогов нет; train и val
```

Скрипт печатает распределения статистик R-пиков (`cycle_analysis.beat_stats`) для чистых, патологических и артефактных окон синтетики и MIT-BIH. Порог проверок выбирается после просмотра этих таблиц (METHODOLOGY 5.4). Test в скрипте недоступен.

```powershell
python scripts\measure_rpeak_quality.py --grid --synthetic data\generated\quality_eval   # + доли окон за кандидатными порогами
python scripts\evaluate_quality_mitbih.py                                                 # проверка блоков качества (шаг 3.2) на MIT-BIH, только измерение
python scripts\diagnose_quality_mitbih.py --synthetic data\generated\quality_eval        # почему блоки реальных записей получают флаги (по записям, train)
```

## Единственная оценка на test (Phase 3, шаг 3.6, конец поставки D2)

```powershell
python scripts\evaluate_test_once.py     # ОДИН раз, когда ничего больше не подбирается
```

Измеряет детектор R-пиков, блочную проверку качества и проверку пропадания R-пиков на test-записях MIT-BIH, печатает результат и сохраняет `reports\test_evaluation.txt` и маркер `data\metadata\test_evaluation_done.json`. Пока маркер есть, повторный запуск отклоняется (`--force` — только осознанно, фиксируется в маркере).

## Фазовое представление (Phase 4, шаг 4.1)

Код: `ecg_phase_ai.phase.CausalHilbert` (каузальный FIR Гильберта, выход с задержкой D = (L−1)/2 отсчётов) и `analytic_reference` (FFT-эталон, не каузален). Параметры: `configs\phase.yaml` (длина 201 выбрана в шаге 4.2). Проверка — `python -m pytest -q tests\unit\test_phase_hilbert.py`.

Шаг 4.2 (выбор длины L): `scripts\evaluate_hilbert.py` сравнивает каузальный фильтр с FFT-эталоном по участкам P, QRS, ST, T и показывает задержку для каждой длины. Только train и val, test недоступен.

Шаг 4.3: `ecg_phase_ai.phase.CausalPhase` из выхода фильтра Гильберта даёт амплитуду, свёрнутую и развёрнутую фазу, мгновенную частоту и маски (`valid`, `frequency_valid`; порог — `mask_min_amplitude` · опорная амплитуда R). Значения не заменяются, ненадёжные отсчёты помечены маской.

Шаг 4.4: варианты фазы V1 (широкая полоса), V2 (узкая полоса 3–20 Гц перед фильтром Гильберта) и V3 (фаза цикла 0…2π между R-пиками): `ecg_phase_ai.phase.CausalPhaseVariant`, `CyclePhaseBuilder`. Полоса V2 выбрана по критерию на train и val (METHODOLOGY 6.4). Измерение свойств: `python scripts\evaluate_phase_variants.py --synthetic data\generated\quality_eval` (test недоступен).

Шаг 5.1: наборы циклов для моделей (окно ЭКГ 252 отсчёта вокруг R, RR, фазовые признаки, метки): `python scripts\build_cycle_sets.py --synthetic data\generated\quality_eval --splits train val` (читает `data\processed\phase_features`, пишет `data\processed\cycle_sets`). Параметры: `configs\cycles.yaml`. Модели в этом шаге не обучаются.

Шаг 5.2: классические baseline (PCA, Isolation Forest, правило по RR/амплитуде): `python scripts\train_baselines.py --synthetic data\generated\quality_eval` (читает `data\processed\cycle_sets`, обучает на чистых нормальных циклах train, печатает предварительные ROC-AUC и PR-AUC на val, сохраняет модели в `models\baselines`). Test не открывается.

Шаг 5.6: метаданные моделей и проверка совместимости. Модели, сохранённые до 5.6, нужно обучить заново (команды выше); затем `python -u scripts\evaluate_thresholds.py --synthetic data\generated\quality_eval --save` записывает пороги в JSON каждой модели (метод не выбирается до Phase 6).

Шаг 5.3: Dense-автоэнкодер (нужен PyTorch): `python scripts\train_autoencoder.py --synthetic data\generated\quality_eval` (обучает на чистых нормальных циклах train на входах A, B (V1), C (V1), ранняя остановка по нормальным циклам val, печатает предварительные ROC-AUC и PR-AUC на val, сохраняет модели в `models\autoencoders`). Test не открывается.

Шаг 5.4: 1D Conv-автоэнкодер (входы A и C): `python scripts\train_autoencoder.py --synthetic data\generated\quality_eval --arch conv --seeds 42 43 44` (по каждому seed своя модель в `models\autoencoders`, в конце среднее и размах AUC и PR). Test не открывается.

Шаг 5.5: пороги на score: `python scripts\evaluate_thresholds.py --synthetic data\generated\quality_eval` (загружает сохранённые модели из `models\baselines` и `models\autoencoders`, печатает пороги fixed, pct, mean+3sd, best-F1, adaptive и их доли найденной патологии и ложных пометок на val; только циклы, не события). Test не открывается.

Шаг 4.6: диагностика неопределённых значений `dphi_qrs`: `python scripts\diagnose_phase_features.py --splits train val` (по записям, по типам ударов, по смещению внутри окна; только чтение).

Шаг 4.5: фазовые признаки цикла (7 чисел для V1 и V2, маски): `python scripts\build_phase_features.py --synthetic data\generated\quality_eval` (train и val; файлы `<запись>_phase.npz` и `.json` в `data\processed\phase_features`). В шаге 4.4 найдена и исправлена ошибка сдвига QRS у V2; после повторного измерения полоса V2 = 3–20 Гц (TD-37).

```powershell
python scripts\evaluate_hilbert.py --synthetic data\generated\quality_eval --splits train
```

## Статус реализации

| Фаза | Статус |
|---|---|
| 0. Планирование | утверждена |
| 1. Окружение | утверждена |
| 2. Генератор ЭКГ | утверждена |
| 3. Обработка сигнала | утверждена (test оценён один раз; итоговый отчёт — `docs/DEVELOPMENT_ROADMAP.md`) |
| 4. Фазовое представление | в работе (шаг 4.1: каузальный FIR Гильберта; выбор длины и признаки впереди) |
| 5–10 | не начаты |

Нереализованные функции не показываются как работающие.
