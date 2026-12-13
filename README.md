# AvitoWinter — ранжирование поисковых результатов

Отдельный репозиторий с одной итоговой итерацией ранжирования: **BaseFull + ансамбль T100/T33**, с BaseFull-гейтом для запросов без следующего события.

## Как устроен пайплайн

Пайплайн оценивает кандидатов внутри каждого поискового запроса. BaseFull использует текст, табличные признаки и историю прошлых дней. T100 и T33 добавляют изменения исходного pCTR между наблюдаемыми показами объявления. При обучении T100 видит весь дневной граф, а T33 — графы с контекстом около трети запросов. При инференсе обе ветки получают весь наблюдаемый граф текущего тестового дня.

```mermaid
flowchart TD
    C["Кандидаты одного тестового дня"] --> D["Коррекция сдвига истории"]
    H["Размеченная история дней 0–4"] --> B["87 признаков BaseFull"]
    D --> B
    D --> P["199 траекторных признаков внутри дня"]
    B --> BM["BaseFull · CatBoost и два LightGBM"]
    B --> X["286 признаков"]
    P --> X
    X --> T1["T100 · CatBoost и LightGBM"]
    X --> T3["T33 · CatBoost и LightGBM"]
    T1 --> M["Среднее T100 и T33, нормализация по запросу"]
    T3 --> M
    P --> G{"Есть следующий показ<br/>хотя бы у одного кандидата?"}
    M --> G
    G -->|Да| S["Оценка ансамбля T100 и T33"]
    G -->|Нет| A["50% ансамбль T100/T33 + 50% BaseFull"]
    BM --> A
    S --> R["Сортировка кандидатов и упаковка топ-10"]
    A --> R
```

- [Каталог всех 286 признаков](docs/features.md) — входные столбцы, формулы и группы.
- [Архитектура и обучение](docs/architecture.md) — цели, параметры семи моделей, разбиение по дням и формула ансамбля.

## Результат этой итерации

На temporal holdout (обучение на днях 0–3, проверка на дне 4) выбранный ансамбль получил NDCG@10 с линейным gain **0.327270**. Один T100/T33 дал **0.325923**; парный bootstrap для прироста при весе BaseFull 0.50: `+0.001347`, 95% CI `[-0.000101, +0.002814]`. Интервал включает ноль. На тесте нет target-разметки, поэтому тестовый NDCG не измерялся.

Сохранённый официальный payload: [`reports/predictions/submission.txt`](reports/predictions/submission.txt). В нём 979,632 кандидата и test ID `e67d5baccf816b64fcfcd41adbb07da8ddbd851b570cc7ddff737dcf96ea066c`.

## Структура

```text
AvitoWinter/
├── README.md
├── requirements.txt
├── train.py                         # validation → финальное обучение → submission
├── infer.py                         # инференс сохранённых моделей
├── avito_winter/
│   ├── base_features.py              # BaseFull
│   ├── colbert_features.py           # ColBERT и rollout-hour alignment
│   ├── ranking_core.py               # T100/T33, BaseV3, de-shift и общие функции
│   ├── semantic_features.py          # замороженные E5-признаки
│   ├── session_trajectory_features.py
│   ├── submission.py
│   └── validation.py
├── models/multilingual-e5-small-distilled-16m/
├── reports/models/avito_winter/
├── reports/predictions/               # payload и отчёты этой итерации
├── docs/                             # каталог признаков и архитектура
└── tests/
```

Датасеты намеренно не входят в репозиторий. E5-эмбеддинги и обученные checkpoint’ы этой итерации уже лежат в репозитории, чтобы можно было запустить `infer.py` без повторного обучения.

## Требования и данные

Проверенная среда: Python 3.13.5. На CPU полный запуск обучения занял около 39 минут на машине, где был получен приложенный результат; время зависит от процессора и доступной памяти.

Положите файлы задания в корень репозитория:

```text
train.csv       # дни 0–4, включая target
test.csv.gz     # тестовые кандидаты, дни 8–12
```

Требуемые колонки проверяются при чтении в `train.py` и `infer.py`. CSV-файлы не коммитятся: они перечислены в `.gitignore`.

Создать окружение и установить зафиксированные зависимости:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Запуск

Полный воспроизводимый цикл — temporal validation, выбор gate-веса, обучение финальных моделей и сборка submission:

```bash
python train.py
```

Для повторной генерации submission по уже сохранённым checkpoint’ам:

```bash
python infer.py
```

Оба запуска сохраняют файлы в `reports/`. `train.py` пересоздаёт checkpoint’ы и отчёты, `infer.py` использует `reports/models/avito_winter/` и выбранный вес из `reports/predictions/validation.json`.

Проверки кода без данных:

```bash
python -m unittest discover -s tests -v
python -m compileall -q train.py infer.py avito_winter
```

## Проверяемые ограничения

- Разбиение holdout сделано по целому дню и не делит `search_id` между train и validation.
- Исторические признаки строятся только по прошлым дням.
- Для train rollout-час дня 3 вычисляется из дней 0–3; временный файл `/tmp/avito_cache` не требуется.
- Пакер сверяет все пары с кандидатами из `test.csv.gz`, проверяет дубликаты и строит test ID.
- Число `0.327270` — результат holdout, а не тестовая метрика и не гарантия score на скрытой разметке.

## Модель эмбеддингов

`models/multilingual-e5-small-distilled-16m/` — статическая дистилляция multilingual E5 от Model2Vec. Карточка модели и сведения о лицензии MIT сохранены рядом с файлами модели. Код этой итерации вызывает локальные `tokenizer.json` и `model.safetensors`, без загрузки модели из сети при запуске.
