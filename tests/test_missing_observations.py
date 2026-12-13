"""Missing observations should not create series or contribute forecast errors."""

import unittest

import numpy as np
import pandas as pd

from autots.evaluator.metrics import (
    containment,
    contour,
    oda,
    unsorted_wasserstein,
    wasserstein,
)
from autots.models.base import PredictionObject
from autots.tools.shaping import long_to_wide


class TestHoldoutGaps(unittest.TestCase):
    def test_single_series_helpers_ignore_unobserved_rows(self):
        actual = np.array([1.0, np.nan, 4.0, 5.0, np.nan])
        forecast = np.array([1.0, 40.0, 4.0, 5.0, -50.0])
        self.assertEqual(containment(forecast, forecast, actual), 1)
        self.assertEqual(contour(actual, forecast), 1)
        self.assertEqual(oda(actual, forecast, 0), 1)
        for distance in (wasserstein, unsorted_wasserstein):
            self.assertEqual(distance(forecast, actual), 0)
            self.assertTrue(np.isnan(distance(forecast, actual * np.nan)))
            missing_forecast = forecast.copy()
            missing_forecast[2] = np.nan
            self.assertTrue(np.isnan(distance(missing_forecast, actual)))

    def test_perfect_forecast_with_different_gaps_in_each_series(self):
        forecast = pd.DataFrame(
            {
                "a": [1, 2, -100, 4, 5, 6],
                "b": [90, 3, 100, 5, -5, 7],
                "empty": [8] * 6,
            }
        )
        actual = pd.DataFrame(
            {
                "a": [1, 2, np.nan, 4, 5, 6],
                "b": [np.nan, 3, np.nan, 5, np.nan, 7],
                "empty": [np.nan] * 6,
            }
        )
        train = pd.DataFrame([[-1] * 3, [0] * 3], columns=actual.columns)
        prediction = PredictionObject(
            forecast=forecast,
            upper_forecast=forecast,
            lower_forecast=forecast,
        ).evaluate(actual, df_train=train)
        metrics = prediction.per_series_metrics
        for name in ("containment", "contour", "oda"):
            self.assertEqual(metrics.loc[name, "a"], 1)
        for name in ("wasserstein", "dwd", "ewmae", "uwmse", "maxe"):
            self.assertEqual(metrics.loc[name, "a"], 0)
        self.assertEqual(metrics.loc["wasserstein", "b"], 0)
        self.assertTrue(np.isnan(metrics.loc["dwd", "b"]))
        for name in (
            "containment",
            "wasserstein",
            "dwd",
            "mate",
            "matse",
            "maxe",
            "underestimate",
            "overestimate",
        ):
            self.assertTrue(np.isnan(metrics.loc[name, "empty"]), name)

    def test_errors_keep_their_original_horizon_weights(self):
        actual = pd.DataFrame({"a": [1, np.nan, 3]})
        forecast = pd.DataFrame({"a": [2, -50, 5]})
        prediction = PredictionObject(
            forecast=forecast,
            upper_forecast=forecast,
            lower_forecast=forecast,
        ).evaluate(actual, df_train=pd.DataFrame({"a": [-1, 0]}))
        metrics = prediction.per_series_metrics.a
        self.assertEqual(metrics["ewmae"], (1 + 10 * 2) / 2)
        self.assertEqual(metrics["uwmse"], (5**2 + (2.5 * 2) ** 2) / 2)
        self.assertEqual(metrics["wasserstein"], (1 + 3) / 2)
        self.assertEqual(metrics["mage"], 1.5)


class TestLongToWide(unittest.TestCase):
    def test_missing_series_ids_and_empty_series(self):
        data = pd.DataFrame(
            {
                "datetime": pd.date_range("2020-01-01", periods=4),
                "series_id": pd.Categorical(
                    ["a", None, "empty", "a"], categories=["a", "unused", "empty"]
                ),
                "value": [1, 2, np.nan, 4],
            }
        )
        wide = long_to_wide(data)
        self.assertEqual(wide.columns.tolist(), ["a", "empty"])
        self.assertTrue(wide["empty"].isna().all())
        self.assertEqual(wide["a"].tolist(), [1, 4])
        multi = long_to_wide(data, aggfunc=["min", "max"])
        self.assertEqual(multi.columns.nlevels, 2)
        self.assertTrue(multi["min"]["empty"].isna().all())

    def test_no_id_column_produces_only_one_series(self):
        data = pd.DataFrame(
            {
                "datetime": pd.date_range("2020-01-01", periods=2),
                "value": [1, 2],
            }
        )
        wide = long_to_wide(data, id_col=None)
        self.assertEqual(wide.shape, (2, 1))
        self.assertEqual(wide.iloc[:, 0].tolist(), [1, 2])
