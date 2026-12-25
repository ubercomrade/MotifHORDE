# План модификации MotifHORDE: train / validation / test

## 0. Инварианты и границы изменений

Сохраняем:

- 4 позиционных CLI-аргумента и имена инструментов `streme`, `meme`, `bamm`,
  `dimont`, `slim`;
- SiteGA в отключённом состоянии со всеми `SITEGA-DISABLED`-маркерами;
- Mimosa 2.1.0 (Rust) API и Tomtom-контракт без изменения ядра сравнения;
- портативные модели `mimosa.write_model`, `all_motifs_in_pfm_form.meme`,
  защиту от перезаписи;
- детерминированные task IDs/порядок результатов, отсутствие вложенного
  параллелизма;
- запрет новых зависимостей, pickle/joblib, бинарников.

Меняется методологический контракт: вместо odd/even bootstrap появляются роли
`train / validation / test`, quality gate и confirmation только для shortlist.

## 0a. Зависимость Mimosa: переход на Rust backend

Mimosa перешла на обязательный native Rust CPU backend (`mimosa._native`);
релиз `mimosa-tool 2.1.0` опубликован на PyPI. Учитываем это в реализации:

- в `pyproject.toml`, `environment.yml` и `README.md` зависимость
  `mimosa-tool>=2.1.0,<2.2`, `uv.lock` обновлён и `uv sync --locked` проверен;
- удалить extras `cuda` и `rocm`, `[tool.uv] conflicts` и все инструкции про
  JAX/GPU/`JAX_PLATFORMS`; перегенерировать `uv.lock`, проверить
  `uv sync --locked`;
- публичный API Mimosa, используемый MotifHORDE, сохраняется; отдельный
  адаптер/обёртка не нужны;
- MotifHORDE остаётся pure-Python пакетом без Rust-кода и build-time
  зависимостей; Rust toolchain нужен только при сборке `mimosa-tool` из
  исходников, готовый wheel его не требует;
- `--jobs` по-прежнему управляет только внешними discovery-задачами; сравнения
  и Monte Carlo выполняются в одном процессе через CPU-ядра Mimosa;
- обновить `MIGRATION.md`: отсутствие GPU extras, mandatory `mimosa._native`,
  новая версия в `statistics.json` (`mimosa_version`), старые результаты не
  перезаписываются;
- добавить contract-проверку установленного native backend и при необходимости
  golden-тест численных результатов; полный набор тестов прогнать против
  Mimosa с Rust backend.

## 1. Схема будущего алгоритма

```mermaid
flowchart TD
    A["Вход: foreground F, background B, promoters P, сетка G,<br/>настройки split"] --> S0["Group-aware стратифицированное разбиение:<br/>train / validation / test = 60% / 20% / 20%<br/>Background делится так же по ролям"]
    S0 --> SM{"Достаточно пиков в validation и test?<br/>ориентир: n >= 500"}
    SM -- "Да" --> S1["Для каждой g из G:<br/>ОДИН discovery на train против train-B"]
    SM -- "Нет" --> FB["Fallback для малых выборок:<br/>repeated group-aware CV<br/>без отдельного test; метрики = validation"]
    S1 --> S2["Оценка каждого мотива на validation<br/>против validation-B"]
    S2 --> S3["Quality gate: primary metric выше порога,<br/>откалиброванного на null;<br/>учёт multiplicity по всей сетке G"]
    S3 --> S4["Дедупликация похожих мотивов<br/>по validation-сравнению"]
    S4 --> S5["Короткий список: top K разнообразных кандидатов"]
    S5 --> S6["Confirmation только на non-test данных:<br/>R повторных split или odd/even внутри train+validation<br/>Считаем долю переоткрытия / stability score"]
    S6 --> S7["Финальный выбор:<br/>confirmed + опционально exploratory tier"]
    S7 --> S8["Refit выбранных комбинаций параметров<br/>на train + validation, то есть на всех non-test данных"]
    S8 --> S9["Сопоставление refit-моделей с проверенными кандидатами<br/>по similarity, one-to-one assignment"]
    S9 --> S10["ОДИН раз оценка финальных моделей на test<br/>против test-B; test не влияет на выбор"]
    S10 --> S11["Запись моделей, MEME и statistics:<br/>отдельно validation metrics, test metrics, stability, split manifest"]
    FB --> S11
    S11 --> DEP["Опционально: deployment-refit на 100% данных<br/>с явной пометкой, что независимого test у него нет"]
```

## 2. Новые модули и типы данных

### Новый `src/motifhorde/splitting.py`

Чистые функции и иммутабельные dataclasses:

- **`SplitSettings`**
  - `train_fraction`, `validation_fraction`, `test_fraction`;
  - `seed`;
  - `min_eval_peaks`;
  - `groups` / источник групп;
  - режим `holdout` или `cv` (fallback для малых выборок);
  - параметры CV (`repeats`, `train_fraction`).
- **`DataSplits`**
  - `train_indices`, `validation_indices`, `test_indices` (кортежи индексов);
  - для `cv` — кортеж фолдов/сплитов;
  - функция-helper `subset(sequences, indices)`.
- **`build_splits(names, sequences, signals, settings)`**
  - group-aware: группы по координатам/локусам/явной таблице групп;
  - стратификация по сигналу, если доступен `--signal-bed`;
  - детерминированное перемешивание групп с seed;
  - проверка, что train/validation/test не пересекаются и не пусты.
- **Группы**
  - извлечение координат из имён в формате
    `name::chrom:start-end(strand)` и объединение перекрывающихся интервалов
    в группы;
  - опциональная таблица `--split-groups` (`name -> group`) имеет приоритет и
    переопределяет группы из имён;
  - если нет ни координат, ни таблицы — группировка точных дублей
    последовательностей, остальные — отдельные группы;
  - если группы не извлечены — предупреждение, что контроль утечки по локусам
    ограничен.
- **Fallback для малых выборок**
  - holdout-режим используется, только если validation и test содержат не меньше
    `min_eval_peaks` (default 100) последовательностей;
  - при `n < 500` или если validation/test меньше `min_eval_peaks`
    автоматически включается repeated group-aware CV без отдельного test
    (default: 2 повтора, train-доля 0.8 внутри каждого split);
  - метрики в этом режиме помечаются как `validation`, а не `test`.

### Изменения в `src/motifhorde/evaluation.py`

- `PerformanceEvaluator` оставляем практически без изменений.
- Выделяем из `Bootstrapper` общий запуск discovery-задач:
  - `DiscoveryTask` (роль, indices, params, пути, seed, output_dir);
  - `run_discovery_tasks(tool, tasks, jobs)` — переиспользуется для screening и
    confirmation;
  - `evaluate_motifs(evaluator, motifs, positives, negatives, err_threshold)`.
- `Bootstrapper` либо заменяется на отдельный `ConfirmationRunner`, либо
  перестаёт использоваться как основной этап. Старые odd/even-функции
  (`_bootstrap_indices`, `_build_bootstrap_tasks`) удаляются, если не нужны для
  confirmation.
- Добавляются dataclasses этапов:
  - `CandidateMotif`: модель, id, params, validation-метрики, gate status,
    origin;
  - `ConfirmationResult`: stability score, доля переоткрытия, метрики по
    сплитам;
  - `FinalMotif` расширяется полями:
    - `tier` (`confirmed` / `exploratory`),
    - `params`,
    - `validation_metrics`,
    - `test_metrics`,
    - `stability`,
    - `fit_source` (refit / fallback).

### Изменения в `src/motifhorde/pipeline.py`

`DeNovoPipeline.run` разбивается на явные стадии:

1. подготовка данных и split-манифеста;
2. screening по сетке параметров;
3. validation gate и дедупликация;
4. confirmation shortlist;
5. финальный отбор и refit на train+validation;
6. однократная оценка на test;
7. запись результатов.

Появляются отдельные функции:

- `_screen_grid(...)`;
- `_select_validation_candidates(...)`;
- `_calibrate_validation_threshold(...)`;
- `_confirm_shortlist(...)`;
- `_refit_selected(...)`;
- `_evaluate_test(...)`;
- `_assign_refit_models(...)` — сопоставление refit-моделей с выбранными
  кандидатами, one-to-one.

`comparison.py` в основном не меняется. Переиспользуем `ComparisonSettings`,
`compare_batch`, `filter_similar`, `_select_nonredundant`. Обновляются только
описания BH-семейств в метаданных и, при необходимости, пути Tomtom-отчётов по
стадиям.

## 3. Алгоритм в коде по шагам

### Шаг 0. Подготовка данных

В `pipeline.run`:

- читаются `peaks`, `background`, `promoters`;
- строятся:
  - `foreground_splits`;
  - `background_splits` — background делится по тем же ролям train/validation/
    test, что и foreground; train-B идёт в discovery, validation-B и test-B —
    только в оценку;
- promoters не делятся и используются только для финального MEME-экспорта;
- split-манифест сохраняется в `output/<tool>/splits.json`;
- до создания выходных директорий валидируются доли, seed, группы, минимальные
  размеры.

### Шаг 1. Screening по grid search

Для каждой комбинации параметров `g`:

- создаётся **одна** discovery-задача на train foreground vs train background;
- discovery запускается через общий `run_discovery_tasks`;
- найденные мотивы оцениваются на validation foreground vs validation
  background;
- результат: список `CandidateMotif` с validation-метриками и `params`.

Количество discovery-задач: `|G|` вместо текущих `2 * |G|`.

### Шаг 2. Quality gate и validation-дедупликация

- Берётся **одна primary metric** из `--metric`; она используется для gate и
  ранжирования. Остальные метрики (auROC, auPRC, pauROC, pauPRC) сохраняются в
  статистике и отчёте, но не управляют отбором.
- Порог:
  - по умолчанию — калибровка по empirical null: распределение метрики на
    shuffled validation-последовательностях (shuffle детерминированный, с
    сохранением состава), квантиль `1 - alpha` (`--validation-alpha`, default
    0.05);
  - поверх кандидатов из всей сетки применяется BH/permutation-поправка;
  - явный `--validation-metric-threshold` переопределяет null-калибровку.
- Кандидаты ниже порога отбрасываются.
- Похожие кандидаты дедуплицируются через существующий comparison
  (Mimosa/Tomtom) на фиксированном наборе `comparison_sequences()`.
- В статистике сохраняются все кандидаты: прошёл gate или нет, причина, метрики,
  параметры, источник порога (null или явный).

### Шаг 3. Confirmation shortlist

- Из прошедших gate и не избыточных кандидатов выбирается top K (default 10,
  настраивается).
- Группируем shortlist по `params`, чтобы не запускать discovery повторно для
  одинаковых параметров.
- Для каждого уникального набора параметров выполняются `R=2` альтернативных
  group-aware split внутри **train+validation**:
  - discovery на train-части split;
  - сравнение найденных мотивов с shortlist-кандидатами по similarity;
  - фиксация, в скольких split кандидат переоткрыт.
- Stability score = доля переоткрытий (и/или метрики по split).
- Кандидат получает `confirmed`, только если переоткрыт в обоих split
  (`--confirmation-min-fraction`, default 1.0); иначе остаётся кандидатом в
  `exploratory`.
- Test не используется.

### Шаг 4. Финальный отбор и refit

- Формируется итоговый список:
  - все `confirmed`;
  - `exploratory` включаются по умолчанию с явной пометкой `tier`
    (`--include-exploratory`, default true; можно отключить флагом
    `--no-include-exploratory`).
- Глобальная дедупликация по similarity.
- Для каждой уникальной комбинации параметров выполняется refit на
  **train + validation** (все non-test данные).
- Refit-модели сопоставляются с выбранными кандидатами:
  - one-to-one greedy assignment по similarity/качеству;
  - если подходящей refit-модели нет, допускается fallback на исходную
    проверенную модель с записью `fit_source`.
- Test в refit не попадает.

### Шаг 5. Оценка на test

- После фиксации финальных моделей один раз вызывается `PerformanceEvaluator`
  на test foreground vs test background.
- Test-метрики записываются отдельно от validation.
- Если пользователь запрашивает deployment-модель на 100% данных:
  - делать отдельным опциональным шагом;
  - помечать, что независимого test у неё нет;
  - не смешивать с валидированными моделями.

## 4. CLI-изменения

Новые опции (рабочие имена можно уточнить):

| Опция | Назначение | Default |
|---|---|---|
| `--split-ratios` | доли train/validation/test | `0.6,0.2,0.2` |
| `--split-groups` | таблица `name -> group` | нет |
| `--min-eval-peaks` | минимум пиков для holdout-режима | `100` |
| `--split-mode` | `holdout` или `cv` | авто: `holdout`, иначе `cv` |
| `--seed` | seed для split/confirmation (сейчас не работает) | `127` |
| `--validation-metric-threshold` | явный порог primary metric (переопределяет null) | нет |
| `--validation-alpha` | уровень для null-калибровки | `0.05` |
| `--null-shuffles` | число shuffled validation-наборов для null | `20` |
| `--confirmation-top-k` | размер shortlist | `10` |
| `--confirmation-splits` | число split для confirmation | `2` |
| `--confirmation-train-fraction` | доля discovery внутри non-test split | `0.7` |
| `--confirmation-min-fraction` | доля переоткрытий для `confirmed` | `1.0` |
| `--include-exploratory` / `--no-include-exploratory` | выводить ли exploratory | `include` |
| `--cv-repeats` | повторы в fallback CV | `2` |
| `--cv-train-fraction` | train-доля внутри каждого CV split | `0.8` |

Правила валидации в `cli.py` и `DeNovoPipeline.__init__/run`:

- доли положительны и в сумме дают 1;
- seed целочисленный;
- threshold конечен и в допустимом диапазоне;
- `top_k`, `splits`, `min_fraction` положительны/в `[0,1]`;
- таблица групп покрывает все foreground-последовательности без дублей;
- всё проверяется до discovery и до создания выходных файлов;
- `--seed` больше не игнорируется: документируется, что он управляет разбиением
  и confirmation, а не seed'ами внешних инструментов.

## 5. Выходы и `statistics.json`

Предлагаемая структура:

```text
output/<tool>/
  splits.json
  screening/
    tasks/<task-id>/...
    models/<candidate-id>/
    statistics.json
  confirmation/
    tasks/<task-id>/...
    models/<candidate-id>/
    statistics.json
  motifs/
    models/rank_001_<name>/
    models/all_motifs_in_pfm_form.meme
    statistics.json
    comparisons.jsonl      # Tomtom only
```

Содержимое:

- `splits.json`:
  - schema version;
  - seed, fractions, mode;
  - роль -> индексы/имена и fingerprint;
  - источник групп.
- `screening/statistics.json`:
  - список всех кандидатов: params, validation metrics, gate pass, причина
    отбрасывания, модель.
- `confirmation/statistics.json`:
  - shortlist, stability score, по каким split переоткрыт.
- `motifs/statistics.json`:
  - финальные модели: `tier`, `params`, `validation_metrics`, `stability`,
    `test_metrics`, `fit_source`;
  - `comparison` с обновлёнными именами BH-семейств;
  - ссылка на split fingerprint.
- `schema_version` поднять до `2` из-за смены ролей и структуры; старые
  результаты не перезаписываются, миграция описывается в `MIGRATION.md`. Старые
  выходы в `bootstrap/` остаются как есть.

`_prepare_output_dirs` должен проверять конфликты по всем новым путям
(`splits.json`, `screening/`, `confirmation/`, `motifs/`).

## 6. Тесты

### Новые unit-тесты

- `test_splitting.py`:
  - доли и размеры;
  - детерминированность от seed;
  - group-aware: перекрывающиеся пики не попадают в разные роли;
  - группировка из координат в именах и из `--split-groups`;
  - стратификация по сигналу;
  - отсутствие пересечений между ролями;
  - fallback в CV при малых n;
  - ошибки при пустых/невалидных долях и группах.
- `test_pipeline_stages.py` (fake discovery):
  - ровно один discovery на комбинацию параметров в screening;
  - discovery получает train foreground и train background;
  - оценка идёт на validation против validation background;
  - gate отбрасывает кандидатов ниже порога;
  - null-калибровка детерминирована;
  - confirmation запускается только для shortlist и только на non-test;
  - confirmed/exploratory tiers;
  - refit на train+validation, test-последовательности не попадают в discovery;
  - test-метрики считаются один раз и сохраняются отдельно;
  - fallback при отсутствии refit-модели;
  - порядок задач/результатов стабилен при `jobs=1` и `jobs>1`;
  - защита от перезаписи.
- `test_cli.py`:
  - новые опции и значения по умолчанию;
  - ошибки валидации;
  - `--seed` меняет split;
  - зависимости и валидация до discovery/записи.

### Обновление существующих тестов

- Переписать тесты, завязанные на `bootstrap/` и odd/even, на новую структуру и
  роли.
- Сохранить тесты `PerformanceEvaluator`, Mimosa contract, comparison helpers.
- Обновить Tomtom-тесты под новые этапы/семейства и пути отчётов.
- Сохранить opt-in integration-тесты и fake-process тесты адаптеров.

## 7. Порядок реализации

1. **Фаза 1. Splitting и подготовка инфраструктуры.**
   - `splitting.py`, dataclasses, split manifest, CLI-валидация;
   - рефакторинг запуска discovery-задач из `Bootstrapper`;
   - unit-тесты; текущий пайплайн ещё работает по-старому.
2. **Фаза 2. Screening + validation.**
   - один discovery на комбинацию на train;
   - оценка на validation;
   - quality gate и null-калибровка;
   - дедупликация и новая структура outputs.
3. **Фаза 3. Confirmation + final.**
   - shortlist confirmation на non-test;
   - tiers;
   - refit на train+validation и assignment;
   - однократная оценка на test;
   - новая статистика и обновлённые comparison-метаданные.
4. **Фаза 4. Документация и проверки.**
   - README, MIGRATION, описание схемы;
   - обновление тестов;
   - `ruff format --check`, `ruff check`, `pytest`, `motifhorde --help`,
     `uv build`, `git diff --check`.

## 8. Принятые решения

Зафиксировано перед началом реализации:

1. **Доли split:** по умолчанию **60/20/20** (train/validation/test).
2. **Группы:** парсить координаты из имён (`name::chr:start-end`) и объединять
   перекрывающиеся интервалы; опциональная `--split-groups` переопределяет
   группы. Без координат и таблицы — независимые группы с предупреждением.
3. **Background:** делится по тем же ролям train/validation/test; train-B идёт
   в discovery, validation-B и test-B — в оценку.
4. **Quality gate:** по умолчанию null-калибровка (`--validation-alpha 0.05`,
   BH по всей сетке), с явным `--validation-metric-threshold` как override.
5. **Primary metric:** одна метрика из `--metric` управляет gate и ранжированием;
   остальные метрики только сохраняются в отчёте.
6. **Confirmation:** `R=2`, `confirmed` требует переоткрытия в обоих split
   (`--confirmation-min-fraction 1.0`); shortlist по умолчанию top 10.
7. **Выходы:** `output/<tool>/{splits.json,screening/,confirmation/,motifs/}` и
   `schema_version: 2`; старые результаты в `bootstrap/` не изменяются,
   изменения описаны в `MIGRATION.md`.
8. **Exploratory и малые выборки:** exploratory выводятся по умолчанию с
   пометкой `tier`; при `n < 500` или меньше 100 пиков в validation/test
   включается repeated group-aware CV (2 повтора, train-доля 0.8) без отдельного
   test, метрики помечаются как validation.
9. **Seed:** default `--seed 127`; управляет split, null-shuffle и confirmation
   split, а не внутренними seed'ами внешних discovery-инструментов (для них
   остаются их собственные опции).
10. **Mimosa:** зависимость переведена на Rust backend, опубликованный релиз
    `mimosa-tool 2.1.0`; пин `>=2.1.0,<2.2`, JAX/GPU extras и документация
    про GPU удалены, MotifHORDE остаётся pure Python.
