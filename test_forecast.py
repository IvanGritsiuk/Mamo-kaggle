"""Проверки на искусственных данных. Запуск — python -m unittest -v"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from forecast import demand_features, forecast, make_submission, save_submission
from validate import metrics


class ForecastTests(unittest.TestCase):
    def test_constant_demand(self):
        history = np.repeat(np.array([[2.0], [100.0], [5000.0]]), 35, axis=1)
        np.testing.assert_allclose(forecast(history), history[:, :3])

    def test_new_and_inactive_skus(self):
        history = np.full((4, 35), 50.0)
        history[0] = 0
        history[1, -6:] = 0
        history[2, :-3] = 0
        history[3, -1] = -20
        original = history.copy()
        result = forecast(history)
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue((result >= 0).all())
        self.assertTrue((result[:2] == 0).all())
        self.assertTrue((result[2] > 0).all())
        np.testing.assert_array_equal(history, original)

    def test_wape_and_mase(self):
        # Один постоянный SKU исключается только из MASE. У второго масштаб равен 2.
        history = np.zeros((2, 13))
        history[1, -1] = 2
        actual = np.array([[-1, 0, 0], [1, 2, 3]])
        stats = metrics(history, actual, np.array([[0, 0, 0], [2, 2, 2]]))
        self.assertAlmostEqual(stats["wape"], 3 / 7)
        self.assertAlmostEqual(stats["median_mase"], 1 / 3)
        self.assertEqual(stats["share_mase_lt_1"], 1)
        self.assertEqual(stats["sku_count"], 1)

    def test_bad_history(self):
        with self.assertRaises(ValueError):
            forecast(np.ones((3, 17)))
        with self.assertRaises(ValueError):
            forecast(np.full((3, 35), np.nan))

    def test_submission_keys(self):
        values = np.arange(1, 1657, dtype=float)
        history = pd.DataFrame(np.repeat(values[:, None], 35, axis=1))
        months = ["2021-12", "2022-01", "2022-02"]
        sample = pd.DataFrame({"id": [f"{i}_{m}" for i in history.index for m in months]})
        test = sample.sample(frac=1, random_state=10).copy()
        test[["sku", "month"]] = test["id"].str.split("_", expand=True)
        shuffled = history.sample(frac=1, random_state=20)
        result = make_submission(shuffled, test, sample)
        self.assertEqual(result.columns.tolist(), ["id", "prediction"])
        self.assertTrue(result["id"].equals(sample["id"]))
        np.testing.assert_allclose(result["prediction"], values.repeat(3))
        with self.assertRaises(ValueError):
            make_submission(history, pd.concat([test, test.head(1)]), sample)
        with self.assertRaises(ValueError):
            make_submission(history, test.iloc[:-1], sample)
        with self.assertRaises(ValueError):
            make_submission(history, test.assign(month="2021-12"), sample)

    def test_demand_features(self):
        history = np.ones((5, 35)) * 100
        history[0, -2:] = 0
        history[1, -2:] = 500
        recent, dispersion = demand_features(history)
        self.assertLess(recent[0, 0], 0)
        self.assertGreater(recent[1, 0], 0)
        for column in (recent, dispersion):
            self.assertTrue((abs(column) <= 1).all())

    def test_submission_file(self):
        data = pd.DataFrame({"id": ["0_2021-12"], "prediction": [1.25]})
        with TemporaryDirectory() as folder:
            target = Path(folder) / "result"
            file = save_submission(data, target)
            self.assertEqual(file, target / "submission.csv")
            pd.testing.assert_frame_equal(data, pd.read_csv(file))
            data.loc[0, "prediction"] = 2.5
            save_submission(data, target)
            pd.testing.assert_frame_equal(data, pd.read_csv(file))
            self.assertEqual(list(target.iterdir()), [file])

    def test_seed_and_dates(self):
        history = np.random.default_rng(42).poisson(70, (60, 35))
        early = forecast(history[:, :23])
        history[:, 23:] = 9999
        np.testing.assert_allclose(early, forecast(history[:, :23]))


if __name__ == "__main__":
    unittest.main()
