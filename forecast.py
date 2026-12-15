"""Прогноз на три месяца. Запуск из папки проекта — python forecast.py"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor


PROJECT_DIR = Path(__file__).resolve().parent
HORIZON = 3
HISTORY_MONTHS = 8
SEED = 42


def tree_features(block):
    """Форма последних 8 месяцев и масштаб продаж каждого товара."""
    # Чем старше месяц, тем меньше его вклад в оценку текущего уровня.
    weights = 0.5 ** np.arange(block.shape[1] - 1, -1, -1)
    scale = np.average(block, weights=weights, axis=1)[:, None].clip(min=1)
    relative = np.sqrt(np.clip(block / scale, 0.01, 10))

    # Короткая и длинная динамика дополняют значения отдельных месяцев.
    momentum = relative[:, -1] / relative[:, -4:-1].mean(axis=1)
    change = relative[:, -3:].mean(axis=1) / relative[:, :5].mean(axis=1)
    features = np.column_stack([
        relative, momentum, change,
        relative[:, -2:].mean(axis=1), relative[:, -3:].mean(axis=1),
        relative.std(axis=1), relative[:, :4].mean(axis=1), np.log1p(scale),
    ])
    return features, scale


def training_data(sales):
    """Собираем примеры переходов к тем же трём месяцам в прошлые годы."""
    features, targets = [], []
    for offset in (12, 24):
        start = sales.shape[1] - offset
        if start < HISTORY_MONTHS:
            continue
        past = sales[:, start - HISTORY_MONTHS:start]
        old_targets = sales[:, start:start + HORIZON]
        active = (past > 0).all(axis=1)
        if not active.any():
            continue

        inputs, scale = tree_features(past[active])
        features.append(inputs)
        # Для целей используем только масштаб, известный до их начала.
        targets.append(np.sqrt(np.clip(old_targets[active] / scale, 0, 5)))

    if not features:
        return None, None
    return np.vstack(features), np.vstack(targets)


def make_trees():
    """Одна модель для всех товаров и трёх месяцев."""
    return ExtraTreesRegressor(
        n_estimators=120, min_samples_leaf=20, max_features=0.65,
        random_state=SEED, n_jobs=1,
    )


def tree_forecast(sales):
    """Одновременно предсказываем три следующих месяца."""
    features, targets = training_data(sales)
    if features is None:
        return np.repeat(sales[:, -3:].mean(axis=1, keepdims=True), HORIZON, axis=1)
    model = make_trees()
    model.fit(features, targets)
    current, level = tree_features(sales[:, -HISTORY_MONTHS:])
    return model.predict(current) ** 2 * level


def seasonal_forecast(sales, fallback):
    """Сглаживаем прошлые пики и учитываем, как меняется спрос на конкретный SKU."""
    result = fallback.copy()
    weights = np.array([1, 2, 4, 8, 16])
    recent = np.average(sales[:, -5:], axis=1, weights=weights)
    for offset in (12, 24):
        start = sales.shape[1] - offset
        if start < 5:
            continue
        past = sales[:, start - 5:start]
        usable = (past > 0).all(axis=1) & (recent > 0)
        if not usable.any():
            continue

        old = np.average(past, axis=1, weights=weights)
        growth = (recent + 1) / (old + 1)
        # Сравниваем с медианой по товарам и ослабляем разовые скачки.
        relative = growth / np.median(growth[usable])
        factor = np.clip(relative, 0.3, 3.0) ** 0.7

        left = sales[:, start - 1:start + 2]
        same = sales[:, start:start + 3]
        right = sales[:, start + 1:start + 4]
        smoothed = (4 * left + 7 * same + 4 * right) / 15
        estimate = smoothed * factor[:, None]
        if offset == 12:
            result[usable] = estimate[usable]
        else:
            result[usable] = (2 * result[usable] + estimate[usable]) / 3
    return result


def smooth_forecast(sales):
    """Ядерная регрессия по времени для каждого товара. Матрица весов общая."""
    size = sales.shape[1]
    months = np.arange(size + HORIZON)
    distance = np.abs(months[:, None] - months[None, :])
    # Для декабря и января календарное расстояние равно одному месяцу.
    remainder = distance % 12
    calendar = np.minimum(remainder, 12 - remainder)
    similarity = np.exp(-distance / 4) + 0.5 * np.exp(-(calendar ** 2) / 8)

    # Регуляризация уменьшает чувствительность к шуму.
    known = similarity[:size, :size] + 0.25 * np.eye(size)
    weights = np.linalg.solve(known, similarity[:size, size:])
    values = np.sqrt(sales)
    level = values[:, -12:].mean(axis=1, keepdims=True)
    smoothed = level + (values - level) @ weights
    return np.maximum(smoothed, 0) ** 2


def clean_sales(history):
    """Проверяем входные данные. Отрицательные продажи обнуляем только в модели."""
    sales = np.asarray(history, dtype=float)
    if sales.ndim != 2 or sales.shape[1] < 12 + HISTORY_MONTHS:
        raise ValueError("Для прогноза нужны как минимум 20 месяцев истории.")
    if not np.isfinite(sales).all():
        raise ValueError("В истории есть пропуски или бесконечные значения.")
    # Исходная таблица остаётся без изменений для честного расчёта метрик.
    return np.maximum(sales, 0)


def robust_score(values):
    """Расстояние от медианы в единицах межквартильного размаха, от −1 до 1."""
    low, middle, high = np.quantile(values, [0.25, 0.50, 0.75])
    return np.clip((values - middle) / (high - low + 1e-6), -1, 1)


def demand_features(sales):
    """Сравниваем текущий спрос с годовым уровнем и измеряем его разброс."""
    year = sales[:, -12:]
    average = year.mean(axis=1)
    # Единица в знаменателе защищает от деления на ноль.
    recent = (year[:, -2:].mean(axis=1) + 1) / (average + 1)
    variability = year.std(axis=1) / (average + 1)
    return robust_score(recent)[:, None], robust_score(variability)[:, None]


def combine_forecasts(sales, trees, seasonal, smooth):
    """Учитываем недавний спрос и то, как сильно продажи менялись за год."""
    recent, variability = demand_features(sales)
    result = 0.50 * seasonal + 0.30 * trees + 0.20 * smooth

    # Для первого месяца отдаём 20% веса последним известным продажам.
    result[:, 0] += 0.20 * (sales[:, -1] - seasonal[:, 0])

    # Меняем доли сезонного прогноза и деревьев, сохраняя сумму весов.
    result += 0.15 * recent * (seasonal - trees)
    result *= 1 - 0.05 * variability

    # Если за полгода продаж не было, оставляем прогноз нулевым.
    result[sales[:, -6:].max(axis=1) == 0] = 0
    return np.maximum(result, 0)


def forecast(history):
    """Строка результата соответствует товару, столбец — месяцу прогноза."""
    sales = clean_sales(history)
    trees = tree_forecast(sales)
    seasonal = seasonal_forecast(sales, fallback=trees)
    smooth = smooth_forecast(sales)
    return combine_forecasts(sales, trees, seasonal, smooth)


def read_table(folder, name):
    """Поддерживаем исходные имена и копии, например train (1).csv."""
    path = Path(folder) / f"{name}.csv"
    if not path.exists():
        path = Path(folder) / f"{name} (1).csv"
    if not path.exists():
        raise FileNotFoundError(f"В папке {folder} нужен файл {name}.csv")
    return pd.read_csv(path)


def load_history(folder):
    train = read_table(folder, "train").set_index("sku", verify_integrity=True)
    months = pd.period_range("2019-01", "2021-11", freq="M").astype(str)
    return train.loc[:, months].sort_index().astype(float)


def prediction_table(skus, months, values):
    ids = [f"{sku}_{month}" for sku in skus for month in months]
    return pd.DataFrame({"id": ids, "prediction": values.ravel()})


def make_submission(history, test, sample):
    months = pd.period_range("2021-12", periods=HORIZON, freq="M").astype(str)
    values = forecast(history.to_numpy())
    predictions = prediction_table(history.index, months, values)

    # Привязываем прогнозы по ключу, даже если CSV отсортированы по-разному.
    keys = test["sku"].astype(str) + "_" + test["month"].astype(str)
    if not keys.equals(test["id"]):
        raise ValueError("В test.csv значения sku и month не соответствуют id.")
    expected = set(predictions["id"])
    if len(expected) != 4968 or set(test["id"]) != expected or set(sample["id"]) != expected:
        raise ValueError("Состав id в train, test и образце не согласован.")
    if test["id"].duplicated().any() or sample["id"].duplicated().any():
        raise ValueError("Найдены повторяющиеся id.")
    result = sample[["id"]].merge(predictions, on="id", how="left", validate="one_to_one")
    if not np.isfinite(result["prediction"]).all():
        raise ValueError("В прогнозе есть пропуски или бесконечные значения.")
    return result


def save_submission(result, folder):
    """Создаём папку при первом запуске и записываем прогноз для Kaggle."""
    output = Path(folder) / "submission.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, float_format="%.8f")
    return output


def main():
    parser = argparse.ArgumentParser(description="Прогноз продаж для Kaggle")
    parser.add_argument("--data", type=Path, default=PROJECT_DIR / "data", help="Папка с CSV")
    parser.add_argument("--out", type=Path, default=PROJECT_DIR / "result", help="Куда записать прогноз")
    args = parser.parse_args()

    history = load_history(args.data)
    test = read_table(args.data, "test")
    sample = read_table(args.data, "sample_submission")
    result = make_submission(history, test, sample)
    output = save_submission(result, args.out)
    print(f"Готово — {output.resolve()} ({len(result)} строк)")


if __name__ == "__main__":
    main()
