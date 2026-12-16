# Прогноз продаж на зиму 2021–2022

Скрипт прогнозирует продажи 1 656 товаров на декабрь 2021, январь и февраль 2022 года по истории с января 2019 по ноябрь 2021. Итоговый файл записывается в **`result/submission.csv`** (4 968 строк).

Описание метода и результатов проверки — в [REPORT.md](REPORT.md).

## Требования

- Python 3.12
- Библиотеки с зафиксированными версиями из `requirements.txt`: numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0
- Расчёт идёт на CPU, видеокарта не нужна. Занимает несколько минут.

## Структура проекта

```
forecast.py            прогноз и запись submission.csv
validate.py            проверка на 13 прошлых датах
sales_forecast.ipynb   тот же прогноз представленный в виде Jupyter-ноутбука
requirements.txt       версии библиотек
data/                  исходные файлы (создаётся вручную, в git не попадает)
result/                submission.csv (создаётся скриптом)
validation/            прогнозы и метрики проверки (создаётся скриптом)
```

## 1. Подготовка данных
Создайте папку и выполните команду 
```bash
git clone https://github.com/IvanGritsiuk/Mamo-kaggle
```
В скопированном репозитория создайте папку `data` рядом с `forecast.py` и положите туда три файла:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

## 2. Установка

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

На Windows вместо второй строки используйте `.venv\Scripts\activate`.

## 3. Прогноз

```bash
python forecast.py
```

Результат: `result/submission.csv` с колонками `id` и `prediction`. При повторном запуске файл перезаписывается. Случайность зафиксирована (`random_state=42`), поэтому два запуска на одних данных дают одинаковый файл.

## 4. Проверка качества

```bash
python validate.py
```

Скрипт выбирает 13 дат с августа 2020 по август 2021. Для каждой даты он обучает модель только на данных до неё и прогнозирует следующие три месяца. Результаты:

- `validation/metrics.csv` — WAPE, медиана MASE и доля товаров с MASE < 1 для каждой даты и каждого способа прогноза;
- `validation/validation_YYYY-MM.csv` — прогнозы для каждой даты в формате, который принимает `evaluate_sku.py`.

Для проверки прошлой зимы положите `evaluate_sku.py` из задания в `data` и выполните:

```bash
python data/evaluate_sku.py --train data/train.csv --submission validation/validation_2020-11.csv --cutoff 2020-11
```

## Примечания

- Папки `data`, `result` и `validation` исключены из git через `.gitignore`. Данные соревнования публиковать нельзя.
  
