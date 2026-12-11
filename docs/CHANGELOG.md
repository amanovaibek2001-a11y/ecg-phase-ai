# CHANGELOG

## Phase 1 — Environment Setup (утверждена)
- Окружение: Python 3.11.9, PyTorch 2.15.0+cu134 (GPU работает), библиотеки зафиксированы в `requirements.txt`.
- Каркас проекта: структура каталогов, пакет `ecg_phase_ai`, `pyproject.toml`, `.gitignore`.
- Проверка окружения: `scripts/check_environment.py`, `tests/unit/test_environment.py`.
- Конфигурация (шаг 1.3): `ecg_phase_ai.config` (dataclass-валидация, загрузка YAML, пользовательские переопределения),
  файлы `configs/{system,signal,streaming,storage,ui}.yaml`, `scripts/show_config.py`, `tests/unit/test_config.py`.
- Хранилище (шаг 1.4): `ecg_phase_ai.storage` (схема SQLite версии 1, WAL, очередь команд UI -> движок, снимок live_state),
  `ecg_phase_ai.utils.utc_now_iso`, `scripts/init_db.py`, `tests/unit/test_storage.py`.
- Технический прототип связи UI <-> движок (шаг 1.5, TD-17): `scripts/prototype_engine.py`, `dashboard/prototype_app.py`,
  `ecg_phase_ai.streaming._prototype` (ВРЕМЕННЫЙ, тестовый синус, не ЭКГ), `resolve_database_path`, интеграционные тесты.
- Шаг 1.6: кнопки прототипа обновляются автоматически (внутри fragment); документы Phase 0 обновлены по итогам фазы
  (статусы TD-12, TD-13, TD-17, запись TD-18, реестр рисков R-11, R-15, R-27, R-28, отчёт по фазе в DEVELOPMENT_ROADMAP).

## Phase 2 — ECG Generator (выполнена, ожидает подтверждения)
- Шаг 2.1: ядро ECGSYN-подобной модели (`ecg_phase_ai.generator`: `Morphology`, `simulate_ecg`, `generate_normal_ecg`),
  секция конфигурации `generator` (`configs/generator.yaml`), `scripts/plot_ecg.py`, `tests/unit/test_generator_core.py`.
  Уравнения и параметры сверены с авторской заметкой McSharry & Clifford (arXiv physics/0406017).
- Шаг 2.2: вариабельность ритма (`generator.rhythm`: `rr_spectrum`, `rr_series`, `rr_plan`, `rr_summary`), бимодальный спектр RR
  по McSharry et al. (2003), параметры `hr_std_bpm`, `hrv_*` в `configs/generator.yaml`, `tests/unit/test_rhythm.py`;
  `generate_normal_ecg(..., seed=, hr_std_bpm=)`; `scripts/plot_ecg.py` показывает RR-интервалы записи.
- Шаг 2.3: аномалии и метки. `ecg_phase_ai.generator`: `anomalies` (6 типов патологии: изменение RR, преждевременное сокращение,
  амплитуда QRS, морфология QRS, сегмент ST, пропущенный/деформированный P или T), `labels` (метки по отсчётам и журнал внесения
  `InjectedEvent`), `generate_anomalous_ecg`, `AnnotatedEcg`; секция конфигурации `anomalies` (`configs/anomalies.yaml`,
  уровни mild/moderate/severe); генератор нормального ритма использует номинальный RR для масштаба; `scripts/plot_anomalies.py`;
  `tests/unit/test_anomalies.py`. Расширение QRS раздвигает зубцы Q и S (высота R сохраняется в пределах нескольких процентов).
- Шаг 2.4: артефакты и шум. `ecg_phase_ai.generator.artifacts`: дрейф изолинии, сетевая помеха (50/60 Гц), мышечный шум,
  пропадание сигнала, насыщение; метка `kind = artifact` (коды типов 101-105), `add_artifacts`, `generate_artifact_ecg`,
  `add_background_noise` (непрерывный шум, не событие); секция конфигурации `artifacts` (`configs/artifacts.yaml`);
  `scripts/plot_anomalies.py --artifacts N`; `tests/unit/test_artifacts.py`.
- Шаг 2.5: наборы данных. `ecg_phase_ai.generator.records` (запись = «виртуальный пациент» + события, все параметры из
  (master_seed, вид, номер)), `ecg_phase_ai.datasets` (NPZ + JSON + CSV, манифест, проверка `verify_dataset`, разбиение по записям),
  секция конфигурации `dataset` (`configs/dataset.yaml`), `scripts/generate_dataset.py`, `scripts/inspect_dataset.py`,
  `tests/unit/test_datasets.py`.
- Шаг 2.6: закрытие фазы. `docs/DATA_DICTIONARY.md`, METHODOLOGY 2.1.1, TD-04 (результат), TD-19…TD-23, реестр рисков
  (R-03, R-04, R-08 → «Снижается»; новые R-29, R-30), отчёт по Phase 2 в DEVELOPMENT_ROADMAP, ARCHITECTURE §12 и §15, README,
  `tests/unit/test_docs.py`.

## Phase 3 — Signal Processing (утверждена)
- Шаги 3.1 и 3.2 (поставка A): `ecg_phase_ai.preprocessing` (`CausalFilter`, `design_sos`, `frequency_response`, `offline_reference`,
  `FrozenNormalizer`, `RollingNormalizer`, `QualityAssessor`), секция конфигурации `preprocessing` (`configs/preprocessing.yaml`),
  `scripts/plot_preprocessing.py`, `scripts/evaluate_quality.py`, `tests/unit/test_preprocessing.py` (53 теста).
  TD-24…TD-26, риски R-31, R-32 (R-10 → «Снижается»), METHODOLOGY 4.1. Нерешено: насыщение не находится блочной статистикой, пороги не проверены на реальных данных.
- Шаг 3.3 (поставка B): `ecg_phase_ai.cycle_analysis` (`RPeakDetector`, `RPeak`), секция конфигурации `rpeak` (`configs/rpeak.yaml`),
  `scripts/evaluate_rpeaks.py`, `scripts/plot_rpeaks.py`, `tests/unit/test_rpeak.py` (25 тестов). TD-27, риск R-33 (R-12 → «Снижается»),
  METHODOLOGY 5.1. Нерешено: на реальных данных не проверено; мало преждевременных ударов в оценке.
- Шаги 3.4 и 3.5 (поставка C): `ecg_phase_ai.datasets.mitbih`, `cycle_analysis.match_beats`, `scripts/inspect_mitbih.py`, `build_mitbih_protocol.py`,
  `evaluate_rpeaks_mitbih.py`, `tests/unit/test_mitbih.py` (15 тестов). TD-28, риск R-34 (R-05 → «Снижается», R-19 → «Закрыт»), METHODOLOGY 2.2, 3, 5.2.
  Нерешено: качество детектора на реальных данных не измерено до запуска на машине пользователя.
- Диагностика детектора на MIT-BIH: `scripts/diagnose_rpeaks_mitbih.py`; первое измерение и причины ошибок — METHODOLOGY 5.2. Настраиваемое определение
  положения R (`localization: polarity | energy`, `refine_window_s`, `energy_smooth_s` в `configs/rpeak.yaml`, по умолчанию прежнее), `scripts/sweep_rpeak_localization.py`,
  тесты (`test_rpeak.py` 33, `test_mitbih.py` 17).
- Шаг 3.5, подбор по train: первое сравнение способов определения положения R (METHODOLOGY 5.2), TD-29, параметры `localization`, `refine_window_s`,
  `energy_smooth_s`, `confirm_window_s` (по умолчанию прежнее поведение), окно подтверждения в `RPeakDetector`, второй набор вариантов в
  `sweep_rpeak_localization.py` (с задержкой), тесты (`test_rpeak.py` 38).
- Шаг 3.5, значения по умолчанию: после двух подборов на train заданы `localization: energy`, `refine_window_s: 0,10`,
  `threshold_factor: 0,30` (было 0,25), `confirm_window_s: 0` (METHODOLOGY 5.2, TD-29); `sweep_rpeak_localization.py --variants second`;
  тест преждевременных ударов разделён: прежнее правило проходит, новое по умолчанию помечено `xfail` (R-33). val: Se 99,45 / PPV 99,55 %, не ухудшился.
- Шаг 3.6, поставка D1: `cycle_analysis.cycles` (`CycleBuilder`, `Cycle`, `midpoint`), `pipeline` (`Pipeline`, `PipelineOutput`), TD-30, METHODOLOGY 5.3,
  `tests/unit/test_cycles.py` (11), `tests/unit/test_pipeline.py` (17); пересмотр: детектор подтверждён на val (Se 99,45 / PPV 99,55 %).
- Шаг 3.6, поставка D2 (начало): `cycle_analysis.beat_stats`, `scripts/measure_rpeak_quality.py` (только измерения, без порогов; test недоступен), `tests/unit/test_beat_stats.py` (11), 2 теста скрипта в `test_mitbih.py`, METHODOLOGY 5.4.
- Шаг 3.6, D2: `measure_rpeak_quality.py --grid` (доли окон за кандидатными порогами), `scripts/evaluate_quality_mitbih.py` (блочная проверка качества шага 3.2 на MIT-BIH, только измерение; test недоступен), 4 теста.
- Шаг 3.6, D2: на MIT-BIH блочная проверка шага 3.2 флагует около 60 % нормальных блоков (R-32 реализовался); `scripts/diagnose_quality_mitbih.py` (только train/val, диагностика по записям), 2 теста.
- Шаг 3.6, D2: диагностика показала причину (опорная амплитуда по MAD не следует высоте QRS на реальных записях; сетевая наводка 60 Гц; clipped у 114, 210, 221, 106). `evaluate_quality_mitbih.py --grid` и `--reference qrs --hf-max`, `diagnose_quality_mitbih.py --plot` (только измерения, порогов не меняют), 2 теста.
- Шаг 3.6, D2: `evaluate_quality_mitbih.py --grid` дополнен мерой `run` (серия отсчётов в точности на максимуме/минимуме блока), 1 тест; результаты сетки и картинок — в METHODOLOGY 5.4.
- Шаг 3.6, D2: новая проверка качества по реальным записям (TD-31): `noisy` — rms выше 40 Гц относительно медианной высоты R опорного отрезка (порог 0,05), `clipped` — серия подряд идущих отсчётов, равных максимуму/минимуму блока (0,015 с). `pipeline.compute_reference` (масштаб и высота R), `QualityAssessor(..., qrs_height=)`, `Pipeline(..., scale=, qrs_height=)`, `extreme_run`; из конфига убраны `quality_plateau_tol`, `quality_plateau_max`, `quality_hf_ratio_max`, добавлены `quality_clip_run_s`, `quality_hf_qrs_max`. Скрипты обновлены, тесты ослаблены/добавлены (см. METHODOLOGY 5.4).
- Шаг 3.6, D2: результат новой проверки на MIT-BIH: нормальные блоки флагуются 2,7 % (train) и 1,3 % (val) вместо 60 %; остаток в основном `flat` (записи 113, 117 на train, 202 и 119 на val: полусекундное подокно без QRS при медленном ритме). `evaluate_quality_mitbih.py --grid` дополнен мерами `sub_min`, `sub_max` (стандартное отклонение полусекундных подокон относительно масштаба и R; только измерение).
- Шаг 3.6, D2: `flat` только при плоских всех подокнах (`quality_flat_fraction_min` 1,0, TD-31): ложные флаги на нормальных блоках MIT-BIH 0,0 % (было 2,0 % и 1,2 %); тест `test_flat_needs_every_subwindow_flat`.
- Шаг 3.6, D2: итог после TD-31 на MIT-BIH: нормальные блоки с флагом 0,7 % (train) и 0,1 % (val), патология 0,5 % и 0,4 %; синтетика: блоки без артефактов 0 %, пропадание 57 % и 58 % блоков (было 98 % и 100 %).
- Шаг 3.6, D2: проверка пропадания R-пиков (TD-32): `cycle_analysis.GapMonitor`, `RPeakGap`, `rpeak.gap_max_s` 3 с, поля `gaps` и `gap_open` в `PipelineOutput`, `scripts/evaluate_gaps_mitbih.py` (только train/val), тесты `test_gaps.py` (9) и тест скрипта.
- Шаг 3.6, D2: проверка пропадания R-пиков на MIT-BIH: train 3 закрытых промежутка (1 оправдан, 2 — потеря ударов детектором в записи 116), val 0; время под флагом 0,04 % и 0,00 %. `tests/unit/test_splits.py`: непересечение train/val/test для протокола MIT-BIH и сгенерированных наборов, если файлы есть на машине.
- Шаг 3.6, D2: `scripts/evaluate_test_once.py` — единственная оценка замороженных компонентов на test MIT-BIH (R-04): детектор R-пиков (допуск 50 и 150 мс, с эталоном wfdb), блочная проверка качества, проверка пропадания R-пиков; отчёт `reports/test_evaluation.txt`; после запуска пишется `data/metadata/test_evaluation_done.json` (время, SHA-256 конфигов и протокола), повторный запуск отклоняется (код 2), `--force` фиксируется в поле `reruns`; при ошибке старта ничего не пишется. 2 теста в `tests/unit/test_mitbih.py` (на малых синтетических записях, настоящий test не затрагивается).
- Шаг 3.6, D2: первый запуск `evaluate_test_once.py` остановился на чтении записи 105 (баг wfdb 6 в формате 212); ничего не посчитано, маркер не записан (test не использован). TD-33: `datasets.mitbih.decode_212` — запасное чтение сигнала из `.dat` только при этой ошибке; `scripts/check_dat_decoder.py` (сравнение с wfdb на всех читаемых записях); 4 теста.
- Шаг 3.6, D2: причина сбоя на записи 105 — обрезанный при скачивании файл `105.dat` (729 088 байт вместо 1 950 000), а не только особенность wfdb. `check_dat_decoder.py`: декодер идентичен wfdb на 94 каналах, 105 отклонён по размеру. `inspect_mitbih.py` теперь сверяет размер `.dat` формата 212 с заголовком и докачивает обрезанный файл; 1 тест.
- Шаг 3.6, D2, **единственная оценка на test** (8 записей, `evaluate_test_once.py`, запуск на машине пользователя, маркер записан): детектор, допуск 50 мс: Se 97,87 / PPV 98,16 % (эталон `xqrs_detect` 94,62 / 96,24 %); допуск 150 мс: 99,35 / 99,64 % (эталон 98,02 / 99,70 %); `V` 84,61 % при 50 мс и 97,93 % при 150 мс; `a` 58,59 % при 150 мс; запись 208 Se 91,44 %. Блочная проверка качества: нормальные блоки 0,5 %, патология 1,4 %. Проверка пропадания: 35 промежутков за 4,01 ч, 0,93 % времени. Результат записан в METHODOLOGY 5.4, R-04, R-12, R-31, R-33 и новый R-35; параметры после просмотра не менялись.

## Phase 4 — Phase Analysis (в работе)
- Шаг 4.1: `ecg_phase_ai.phase` — `CausalHilbert` (каузальный FIR Гильберта типа III с потоковым состоянием, I и Q с общей задержкой D = (L−1)/2), `design_hilbert`, `analytic_reference` (FFT-эталон, только для сравнения), `HilbertOutput`; секция конфигурации `phase` (`configs/phase.yaml`, длина 101 временная, окно Хэмминга или Кайзера); TD-34; METHODOLOGY 6.2; `tests/unit/test_phase_hilbert.py` (29 тестов). Измерения только на синусоидах; на ЭКГ и выбор длины — шаг 4.2.
- Шаг 4.2 (начало): `scripts/evaluate_hilbert.py` — ошибка амплитуды, квадратуры и фазы каузального FIR против FFT-эталона по участкам P, QRS, ST, T и задержка для набора длин L (train и val, test недоступен; вердикт по порогам `--max-amp`, `--max-phase`); 3 теста; METHODOLOGY 6.2. Результаты измерений на реальных данных — после запуска пользователем.
- Шаг 4.2: результат на train (синтетика 60 и MIT-BIH 26 записей): ошибка убывает с длиной, критерию (амплитуда ≤ 0,10 R в P/QRS/ST/T, фаза ≤ 0,20 рад в QRS) на train удовлетворяет L = 201 (задержка 278 мс); TD-35, METHODOLOGY 6.2; в `evaluate_hilbert.py` вердикт по фазе только в QRS (тест); проверка на val впереди.
- Шаг 4.2, результат на val: критерию (амплитуда ≤ 0,10 R в P/QRS/ST/T, фаза ≤ 0,20 рад в QRS) удовлетворяют L = 151, 201 и 301; L = 101 нет. По согласованной процедуре выбрана L = 201 (задержка 278 мс): `configs/phase.yaml` и значение по умолчанию `PhaseConfig` изменены со 101 на 201; TD-35 принято; L = 101 остаётся вторым вариантом для Exp. 3.
- Шаг 4.3: `CausalPhase` и `phase_from_iq` (`ecg_phase_ai.phase.analytic`): амплитуда, свёрнутая и развёрнутая фаза, мгновенная частота, маски `valid` и `frequency_valid` по доле опорной амплитуды (`mask_min_amplitude` 0,1 в `configs/phase.yaml`); TD-36; 19 тестов.
- Шаг 4.4: варианты фазового представления (`CausalPhaseVariant` V1/V2, `NarrowBand`, `phase_reference_amplitude`, `CyclePhaseBuilder` V3), параметры `narrow_*` в `configs/phase.yaml`, скрипт `scripts/evaluate_phase_variants.py` (train и val), TD-37; 18 тестов (16 в `test_phase_variants.py` и 2 на скрипт в `test_mitbih.py`).
- Шаг 4.4, результаты на train и val: критерий (QRS определена не менее 95 %, в P и T не хуже V1 минус 30 п.п.) выполняет полоса V2 5–15 Гц (train и val); 3–20 Гц только на val, 8–20 Гц нет. V3: сдвиг R на 50 мс даёт ошибку фазы p50 0,34–0,43 рад. Метрики — свойства сигнала, не качество обнаружения (Exp. 3). Тестов 462 (1 xfail).
- Шаг 4.4, ИСПРАВЛЕНИЕ: опорная амплитуда V2 и участки измерения брались в R, а QRS у V2 сдвинут полосовым фильтром на 16 отсчётов; исправлено (`CausalPhaseVariant.shift`), результаты на train и val выше недействительны для V2. Перезапуск на train и val: критерий выполняет полоса 3–20 Гц, 5–15 Гц не выполняет (T-зубец), 8–20 Гц не выполняет; V2 = 3–20 Гц (`narrow_low_hz` 3, `narrow_high_hz` 20, сдвиг QRS 9 отсчётов).
- Шаг 4.5: фазовые признаки цикла для V1 и V2 (`CycleFeatureExtractor`, `PhaseFeaturePipeline`, `extract_record_features`, `save_phase_features`; 7 признаков, маски, `ready_at`), скрипт `scripts/build_phase_features.py` (train и val), параметры `qrs_half_window_s` и `min_frequency_samples` в `configs/phase.yaml`, TD-38.
- Phase 4 закрыта по подтверждению пользователя (2026-12-10).
- Шаг 4.6 (итог): результаты второго запуска диагностики (левый край окна, не-`N` удары) в METHODOLOGY 6.4; итоговый отчёт Phase 4 в DEVELOPMENT_ROADMAP; R-36 и TD-38 дополнены; фаза ожидает подтверждения пользователя.
- Шаг 4.6 (продолжение): диагностика `dphi_qrs` дополнена долей неопределённых по типам ударов MIT-BIH и анализом смещения внутри окна R ± 0,04 с (повторный прогон фазовой цепочки, тест совпадения с сохранёнными признаками); результаты первого запуска внесены в METHODOLOGY 6.2.
- Шаг 4.6 (начало): `scripts/diagnose_phase_features.py` (диагностика `dphi_qrs` по записям, train и val); литературный раздел METHODOLOGY 6.3 (три проверенные ссылки, оговорки); реестр рисков 1.5 (R-36, пометки R-02 и R-33).

## Phase 5 — Neural Network (в работе)
- Шаг 5.1: наборы циклов для моделей (TD-39): секция `cycles` (`configs/cycles.yaml`, окно 0,25 с до R и 0,45 с после R), модуль `ecg_phase_ai.features` (окно, метки по правилу TD-28 для синтетики и MIT-BIH, `normal_train_mask`, `context_indices`, `assemble_input` для входов A/B/C, сохранение и загрузка), скрипт `scripts/build_cycle_sets.py` (train и val; файлы `<запись>_cycles.npz` и `.json` в `data/processed/cycle_sets`), тесты `tests/unit/test_cycle_sets.py` (15) и 3 теста скрипта в `test_mitbih.py`. Ничего не обучалось и не измерялось.
- Шаг 5.2: классические baseline (TD-40): секция `baselines` (`configs/baselines.yaml`), модуль `ecg_phase_ai.models` (`AnomalyModel`, `Standardizer`, `design_matrix`, `PcaReconstruction`, `IsolationForestModel`, `RuleBaseline`, `save_model`, `load_model`), скрипт `scripts/train_baselines.py` (ветки `synthetic` и `mitbih`, предварительная проверка на val, модели в `models/baselines`), тесты `tests/unit/test_baselines.py` (16) и 2 теста скрипта в `test_mitbih.py`. Результаты 5.1 записаны в METHODOLOGY 7. Test не открывался.
- Шаг 5.2 (результаты запуска пользователя записаны в METHODOLOGY 8) и шаг 5.3: Dense-автоэнкодер (TD-41): секции `model` и `training` (`configs/model.yaml`, `configs/training.yaml`), модуль `ecg_phase_ai.training` (цикл обучения с ранней остановкой, лучшие веса, история, seed, устройство), `ecg_phase_ai.models.autoencoder` (`DenseAutoencoder`, `save_autoencoder`, `load_autoencoder`), общие функции предварительной проверки `models.preliminary`, скрипт `scripts/train_autoencoder.py` (модели в `models/autoencoders`), тесты `tests/unit/test_autoencoder.py` (15) и 2 теста скрипта в `test_mitbih.py`. Test не открывался.
- Шаг 5.3 (результаты запуска пользователя записаны в METHODOLOGY 8) и шаг 5.4: 1D Conv-автоэнкодер (TD-42): поля `conv_*` секции `model`, `ConvAutoencoder` и `ConvNet` в `ecg_phase_ai.models.autoencoder` (входы A и C; окно через свёртки, RR и фазовые признаки через боковую ветвь), общий базовый класс автоэнкодеров, загрузка по типу файла; скрипт `scripts/train_autoencoder.py` получил `--arch dense|conv`, `--seeds` (среднее и размах по seed) и печатает реально выбранное устройство. Тесты: ещё 8 в `test_autoencoder.py` и 1 в `test_mitbih.py`. Test не открывался.
- Шаг 5.7: итоговый отчёт по Phase 5 в DEVELOPMENT_ROADMAP, реестр рисков 1.6 (R-37 добавлен; R-01, R-03, R-04, R-29, R-34 пересмотрены), METHODOLOGY 9 дополнен результатами повторного запуска после 5.6. Фаза ждёт подтверждения пользователя.
- Шаг 5.6 (TD-44): общие метаданные моделей (`models.metadata`), единая загрузка с проверкой совместимости конфигурации (`models.registry.load_model_checked`; модели до 5.6 отклоняются, нужно обучить заново), `save_model` и `save_autoencoder` принимают `config`, `evaluate_thresholds.py --save` записывает пороги в JSON модели без выбора метода; тесты `tests/unit/test_model_metadata.py` (15) и расширенный тест скрипта. Результаты запуска 5.5 записаны в METHODOLOGY 9. Test не открывался.
- Шаг 5.4 (результаты запуска пользователя записаны в METHODOLOGY 8) и шаг 5.5: пороги (TD-43): секция `thresholds` (`configs/thresholds.yaml`), модуль `ecg_phase_ai.detection` (`fixed_threshold`, `percentile_threshold`, `mean_std_threshold`, `best_f1_threshold`, `adaptive_ratio`, `apply_threshold`), скрипт `scripts/evaluate_thresholds.py` (по сохранённым моделям; на уровне циклов; числа на тех же циклах, из которых получен порог, помечены `*`), тесты `tests/unit/test_thresholds.py` (6) и 2 теста скрипта в `test_mitbih.py`. Test не открывался.

## Phase 6 — Model Evaluation (в работе)
- Шаг 6.1 (TD-45): `ecg_phase_ai.evaluation.metrics` (ROC-AUC, PR-AUC, метрики при пороге, строки по записям, bootstrap по записям, парное сравнение A/B/C), `tests/unit/test_evaluation_metrics.py` (23 теста на контрольных примерах).
- Шаг 6.2 (TD-46): `ecg_phase_ai.evaluation.events` (события, тревоги k из m с гистерезисом, сопоставление с допусками, ложные тревоги в час, задержка, bootstrap по записям), секция `evaluation` и `configs/evaluation.yaml`, `tests/unit/test_evaluation_events.py` (16 тестов с ручными расчётами).
- Шаг 6.3 (TD-47): `ecg_phase_ai.evaluation.experiments` (оценка циклов моделью, выравнивание на общие циклы, парное сравнение, правило по seed), параметр `seed_agreement` в `configs/evaluation.yaml`, `scripts/evaluate_inputs.py` (Exp. 3 на val: результаты в `experiments/exp3`), `tests/unit/test_evaluation_experiments.py` (9 тестов) и сквозной тест скрипта в `tests/unit/test_mitbih.py`. Параметр `--bootstrap-n`, прогресс в stderr и запись результатов после каждой ветки добавлены после первого запуска (ноутбук ушёл в сон). Запуск Exp. 3 на данных пользователя выполнен (val; 5 seed; 1000 повторов bootstrap); результаты и чтение по правилу TD-47 — METHODOLOGY 11.
- Шаг 6.4 (TD-48): `ecg_phase_ai.evaluation.threshold_selection` (порог по другим записям, правило выбора), `models.write_selected_method`, параметры `selection_fpr_cap` и `selection_f1_tie` в `configs/evaluation.yaml`, `scripts/select_threshold.py` (результаты в `experiments/threshold_selection`, `--save` пишет пороги и `selected_method` в JSON моделей), `tests/unit/test_threshold_selection.py` (10 тестов) и сквозной тест скрипта в `tests/unit/test_mitbih.py`. Запуск на val выполнен: mitbih pct, synthetic mean+3σ.
- Шаг 6.5 (TD-49): `ecg_phase_ai.evaluation.transfer` (калибровочные циклы, пересчёт центра стандартизатора, порог по калибровке), `operating_point` в `threshold_selection`, `scripts/evaluate_transfer.py` (Exp. 2; результаты в `experiments/transfer`), `tests/unit/test_evaluation_transfer.py` (9 тестов) и сквозной тест скрипта в `tests/unit/test_mitbih.py`. Запуск на данных пользователя ещё не выполнен.

