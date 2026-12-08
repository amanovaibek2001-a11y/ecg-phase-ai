# DATA DICTIONARY — ECG-PHASE AI

**Версия документа:** 1.0 (конец Phase 2)
**Что описывает:** файлы и поля синтетических наборов данных (`ecg_phase_ai.datasets`), коды меток, журнал внесённых событий.
Данные реальных баз (MIT-BIH) добавятся в Phase 3 и описываются отдельным разделом.

> Синтетические записи — результат стилизованной модели, а не записи сердца. Метки патологии не являются клиническими диагнозами.
> Все значения сигнала — в условных единицах модели (R-пик номинального удара = `generator.r_amplitude`, по умолчанию 1,0; изолиния = 0).

---

## 1. Структура набора

```
<каталог набора>/
├── dataset.json          манифест (записывается последним: нет файла — генерация не завершена)
├── splits.json           идентификаторы записей train / val / test
└── records/
    ├── <id>.npz          сигнал и метки по отсчётам
    ├── <id>.json         метаданные записи и журнал внесённых событий
    └── <id>.csv          текстовая копия (только если включён csv_export / --csv)
```

**Идентификатор записи:** `<вид>-<номер из 4 цифр>`, например `moderate-0007`, `noise_artifacts-0003`.
Виды: `normal`, `mild`, `moderate`, `severe`, `noise_artifacts`.

**Seed записи** — число uint32 из `SeedSequence([master_seed, crc32(вид), номер])`; запись воссоздаётся отдельно от остальных.

Проверка набора: `python scripts\inspect_dataset.py <каталог>` (`verify_dataset`: контрольные суммы, длины, согласованность разбиения).

---

## 2. Файл `<id>.npz`

Сжатый архив NumPy (`numpy.savez_compressed`); `n` — число отсчётов записи, `m` — число ударов.

| Ключ | Тип | Форма | Смысл |
|---|---|---|---|
| `signal` | float32 | (n,) | ЭКГ в условных единицах |
| `fs` | float64 | скаляр | частота дискретизации, Гц (по умолчанию 360) |
| `kind` | int8 | (n,) | вид отсчёта: 0 норма, 1 патология, 2 артефакт |
| `anomaly_type` | int16 | (n,) | код типа события (раздел 5.2), 0 — нет события |
| `severity` | int8 | (n,) | уровень события: 0 нет, 1 mild, 2 moderate, 3 severe |
| `event_id` | int16 | (n,) | номер события в записи (с 1), 0 — нет события |
| `r_samples` | int32 | (m,) | отсчёт R-пика каждого удара записи (истина по построению модели) |
| `beat_bounds_s` | float64 | — | границы сердечных циклов, секунды от начала записи |
| `rr_s` | float64 | — | план интервалов RR, секунды; может содержать удары за концом записи |

Метки хранятся отдельными массивами «по отсчётам», чтобы строить метки окон и событийную оценку при любых границах.

---

## 3. Файл `<id>.json` (метаданные записи)

| Поле | Смысл |
|---|---|
| `schema_version` | версия формата (сейчас 1) |
| `record_id`, `kind`, `index` | идентификатор, вид, номер внутри вида |
| `split` | `train`, `val` или `test` |
| `seed` | seed записи |
| `severity` | уровень событий записи; `null` у `normal` |
| `fs`, `n_samples`, `duration_s` | частота, число отсчётов, длительность |
| `profile` | параметры «виртуального пациента» (3.1) |
| `background_noise_rms` | RMS непрерывного белого шума записи (не событие, не размечается) |
| `n_events_requested`, `n_events` | сколько событий запрошено и сколько внесено фактически |
| `events` | журнал внесённых событий (раздел 4) |
| `signal_sha256` | SHA-256 сохранённых отсчётов (little-endian float32), не зависит от сжатия NPZ |
| `files` | имена файлов `npz` и `csv` (`null`, если CSV нет) |
| `synthetic` | всегда `true` |

### 3.1. Профиль записи (`profile`)

Значения берутся равномерно из диапазонов секции `profile` файла `configs/dataset.yaml` (значения по умолчанию в скобках).

| Поле | Диапазон | Смысл |
|---|---|---|
| `heart_rate_bpm` | 55–95 | средний пульс |
| `hr_std_bpm` | 0,5–3,0 | стандартное отклонение пульса (вариабельность) |
| `p_amplitude_scale` | 0,8–1,2 | масштаб амплитуды зубца P |
| `qrs_amplitude_scale` | 0,85–1,15 | масштаб QRS |
| `t_amplitude_scale` | 0,8–1,2 | масштаб T |
| `width_scale` | 0,9–1,1 | масштаб ширины зубцов |
| `background_noise_rms` | 0–0,02 | уровень фонового шума |

Диапазоны — настройка стилизованной модели, а не статистика популяции.

---

## 4. Журнал событий (`events[]`)

| Поле | Смысл |
|---|---|
| `event_id` | номер события, с 1 |
| `kind` | `pathology` или `artifact` |
| `anomaly_type` | имя типа (5.2) |
| `severity` | `mild`, `moderate`, `severe` |
| `first_beat`, `last_beat` | номера ударов (включительно); `null` у артефактов |
| `start_sample`, `end_sample` | границы в отсчётах, полуинтервал `[start, end)` |
| `start_s`, `end_s` | те же границы в секундах |
| `params` | параметры события (4.1) |
| `is_injected` | всегда `true` у синтетики: отличает внесённые аномалии от аномалий реальных записей (SRS §23.3) |

**Границы патологического события** — целые сердечные циклы. Влияние события на сигнал может начинаться чуть раньше (у преждевременного удара укорочен предыдущий интервал) и заканчиваться позже (около 1 с затухания модели; после изменения RR сдвигаются последующие удары). Для сопоставления и оценки задержки необходимы допуски (Phase 6).

### 4.1. Параметры по типам

| Тип | Поля `params` |
|---|---|
| `rr_change` | `direction` (`faster`/`slower`), `rr_factor` |
| `premature_beat` | `coupling`, `qrs_width`, `p_scale`, `t_scale`, `rr_before_s`, `rr_after_s` |
| `qrs_amplitude` | `direction` (`down`/`up`), `amplitude_factor` |
| `qrs_morphology` | `qrs_width` |
| `st_change` | `direction` (`up`/`down`), `st_shift` (со знаком) |
| `missing_component` | `component` (`P`/`T`), `amplitude_factor` |
| `baseline_wander` | `frequency_hz`, `amplitude` |
| `powerline` | `frequency_hz`, `amplitude` |
| `muscle_noise` | `rms`, `band_hz` |
| `dropout` | `duration_s` |
| `saturation` | `limit` |

---

## 5. Коды меток

### 5.1. Вид (`kind`) и уровень (`severity`)

| Код | `kind` | Код | `severity` |
|---|---|---|---|
| 0 | normal | 0 | none |
| 1 | pathology | 1 | mild |
| 2 | artifact | 2 | moderate |
| | | 3 | severe |

Артефакт не является аномалией сердца и в положительный класс не входит (TD-06): он относится к каналу качества сигнала.

### 5.2. Тип события (`anomaly_type`)

| Код | Имя | Вид | Что делает |
|---|---|---|---|
| 0 | `none` | — | нет события |
| 1 | `rr_change` | pathology | интервалы RR короче или длиннее нормы |
| 2 | `premature_beat` | pathology | преждевременный удар с полной компенсаторной паузой |
| 3 | `qrs_amplitude` | pathology | QRS выше или ниже |
| 4 | `qrs_morphology` | pathology | QRS шире, высота R сохраняется |
| 5 | `st_change` | pathology | сегмент ST сдвинут вверх или вниз |
| 6 | `missing_component` | pathology | зубец P или T ослаблен, отсутствует или перевёрнут |
| 101 | `baseline_wander` | artifact | дрейф изолинии |
| 102 | `powerline` | artifact | сетевая помеха (`artifacts.powerline_hz`) |
| 103 | `muscle_noise` | artifact | мышечный шум |
| 104 | `dropout` | artifact | пропадание сигнала: плоская линия |
| 105 | `saturation` | artifact | насыщение: обрезка по `±limit` |

---

## 6. Файлы `dataset.json` и `splits.json`

`dataset.json`: `schema_version`; `kind` (описание типа набора); `master_seed`; `duration_s`, `fs`; `csv`; `sets` (по каждому виду: `n_records`, `record_ids`); `n_records`; `split_counts` (число записей по train/val/test); `config` (снимок секций `signal`, `generator`, `anomalies`, `artifacts`, `dataset`); `versions` (`ecg_phase_ai`, `python`, `numpy`, `scipy`, `platform`); `created_at` (UTC, единственное недетерминированное поле).

`splits.json`: `{"train": [...], "val": [...], "test": [...]}` — идентификаторы записей. Разбиение — **по записям**, внутри каждого вида отдельно, воспроизводимо из master seed. При малом числе записей вида выборка может оказаться пустой.

---

## 7. CSV (необязательно)

Заголовок: `sample,time_s,signal,kind,anomaly_type,severity,event_id`. Одна строка на отсчёт. Источник истины — NPZ.

---

## 8. Конфигурация, влияющая на данные

| Файл | Что определяет |
|---|---|
| `signal.yaml` | частота дискретизации |
| `generator.yaml` | параметры модели, вариабельность RR |
| `anomalies.yaml` | размещение событий, уровни патологии |
| `artifacts.yaml` | уровни артефактов, частота сети, фоновый шум |
| `dataset.yaml` | число записей, длительность, профили, разбиение, master seed |

---

## 9. Протокол MIT-BIH (`data/metadata/mitbih_protocol.json`, Phase 3, шаг 3.4)

Создаётся `scripts/build_mitbih_protocol.py`; правила — TD-28.

| Поле | Содержимое |
|---|---|
| `version` | версия формата (1) |
| `database`, `channel`, `seed`, `fractions` | база (`mitdb`), канал (`MLII`), seed разбиения, доли train/val/test |
| `rules` | символы ударов и шума, правила групп и меток окон (в виде текста) |
| `excluded` | исключённые записи и причина (`paced beats`, `no channel MLII`, `no beat annotations`) |
| `group_of` | группа каждой включённой записи: `mostly_normal`, `mixed`, `mostly_abnormal` |
| `splits` | списки записей `train`, `val`, `test` (без пересечений) |
| `stats` | по записи: каналы, `fs`, `n_samples`, `n_beats`, `n_normal`, `n_noise_marks`, `paced` |
