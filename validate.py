"""Скользящая проверка на 13 датах. Запуск — python validate.py"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import HORIZON, PROJECT_DIR, forecast, load_history, prediction_table


def metrics(history, actual, prediction):
    """Формулы из evaluate_sku.py. Для метрик берём оригинальные продажи."""
    error = np.abs(actual - prediction)
    denominator = np.abs(actual).sum()
    if denominator == 0:
        raise ValueError("Невозможно посчитать WAPE при нулевом факте.")

    differences = np.abs(history[:, 12:] - history[:, :-12])
    scale = differences.mean(axis=1)
    valid = scale > 0
    mase = error.mean(axis=1)[valid] / scale[valid]
    return {
        "wape": error.sum() / denominator,
        "median_mase": np.median(mase) if valid.any() else np.nan,
        "share_mase_lt_1": np.mean(mase < 1) if valid.any() else np.nan,
        "sku_count": int(valid.sum()),
    }


def backtest(sales, folder):
    """У каждой даты свой набор данных для обучения и следующие три месяца для оценки."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for cutoff in pd.period_range("2020-08", "2021-08", freq="M").astype(str):
        stop = sales.columns.get_loc(cutoff) + 1
        history = sales.iloc[:, :stop].to_numpy()
        held_out = sales.iloc[:, stop:stop + HORIZON]
        predictions = {
            "year_ago": history[:, -12:-9],
            "last_month": np.repeat(history[:, [-1]], HORIZON, axis=1),
            "mean_12": np.repeat(history[:, -12:].mean(axis=1, keepdims=True), HORIZON, axis=1),
            "forecast": forecast(history),
        }
        for name, predicted in predictions.items():
            row = metrics(history, held_out.to_numpy(), predicted)
            records.append({"cutoff": cutoff, "model": name, **row})

        # Скрипт преподавателя принимает отдельный файл на каждый период.
        table = prediction_table(sales.index, held_out.columns, predictions["forecast"])
        table.to_csv(folder / f"validation_{cutoff}.csv", index=False, float_format="%.8f")

    scores = pd.DataFrame(records)
    scores.to_csv(folder / "metrics.csv", index=False)
    return scores


def main():
    parser = argparse.ArgumentParser(description="WAPE и MASE на прошлых периодах")
    parser.add_argument("--data", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument("--out", type=Path, default=PROJECT_DIR / "validation")
    args = parser.parse_args()
    scores = backtest(load_history(args.data), args.out)
    table = scores.pivot(index="cutoff", columns="model", values="wape")
    table = table.rename(columns={
        "forecast": "Модель", "last_month": "Последний месяц",
        "mean_12": "Среднее за год", "year_ago": "Год назад",
    })
    print(table.round(5).to_string())
    print("\nСредний WAPE на пяти непересекающихся периодах")
    print(table.iloc[::3].mean().round(5).to_string())
    print("\nКачество прогноза по товарам")
    print(scores.loc[scores["model"] == "forecast", [
        "cutoff", "median_mase", "share_mase_lt_1", "sku_count",
    ]].round(4).to_string(index=False))
    print(f"Все метрики записаны в {args.out / 'metrics.csv'}")


if __name__ == "__main__":
    main()
