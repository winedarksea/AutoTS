# -*- coding: utf-8 -*-
"""SeasonalNaive's opt-in interval from its own seasonal errors."""
import unittest

import numpy as np
import pandas as pd

from autots.models.basics import SeasonalNaive


def seasonal_frame(rows=24 * 40, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    cycle = 50 * np.sin(np.arange(rows) * 2 * np.pi / 24)
    index = pd.date_range("2024-01-01", periods=rows, freq="h")
    return pd.DataFrame(
        {"a": 500 + cycle + rng.normal(0, noise, rows), "b": 5 + rng.normal(0, noise, rows)},
        index=index,
    )


class TestSeasonalNaiveInterval(unittest.TestCase):
    def test_margin_matches_seasonal_error_and_grows_per_season(self):
        df = seasonal_frame()
        model = SeasonalNaive(
            frequency="h", prediction_interval=0.8, lag_1=24, interval_method="seasonal_residual"
        ).fit(df)
        prediction = model.predict(48)
        margin = (prediction.upper_forecast - prediction.forecast)["a"].to_numpy()
        # difference of two noisy points: sd = sqrt(2) * noise; 80% central z = 1.2816
        np.testing.assert_allclose(margin[:24], 1.2816 * np.sqrt(2), rtol=0.1)
        np.testing.assert_allclose(margin[24:] / margin[:24], np.sqrt(2), rtol=1e-6)
        np.testing.assert_allclose(
            (prediction.forecast - prediction.lower_forecast).to_numpy(),
            (prediction.upper_forecast - prediction.forecast).to_numpy(),
        )

    def test_interval_covers_about_the_requested_share(self):
        df = seasonal_frame(seed=1)
        train, test = df.iloc[:-24], df.iloc[-24:]
        prediction = (
            SeasonalNaive(
                frequency="h", prediction_interval=0.8, lag_1=24,
                interval_method="seasonal_residual",
            )
            .fit(train)
            .predict(24)
        )
        inside = (test.to_numpy() >= prediction.lower_forecast.to_numpy()) & (
            test.to_numpy() <= prediction.upper_forecast.to_numpy()
        )
        self.assertGreater(inside.mean(), 0.6)
        self.assertLess(inside.mean(), 0.95)

    def test_much_tighter_than_the_default_on_seasonal_data(self):
        df = seasonal_frame()
        default = SeasonalNaive(frequency="h", prediction_interval=0.8, lag_1=24).fit(df.copy())
        residual = SeasonalNaive(
            frequency="h", prediction_interval=0.8, lag_1=24, interval_method="seasonal_residual"
        ).fit(df.copy())
        width = lambda p: (p.upper_forecast - p.lower_forecast)["a"].mean()  # noqa: E731
        self.assertLess(width(residual.predict(24)) * 3, width(default.predict(24)))

    def test_default_parameters_are_unchanged(self):
        self.assertEqual(
            SeasonalNaive(lag_1=7).get_params(), {"method": "lastvalue", "lag_1": 7, "lag_2": None}
        )
        self.assertEqual(
            SeasonalNaive(lag_1=7, interval_method="seasonal_residual").get_params()[
                "interval_method"
            ],
            "seasonal_residual",
        )

    def test_series_without_history_gets_a_zero_margin_not_nan(self):
        df = seasonal_frame(rows=72)
        df["b"] = np.nan
        df.iloc[-1, 1] = 3.0
        prediction = (
            SeasonalNaive(frequency="h", lag_1=24, interval_method="seasonal_residual")
            .fit(df)
            .predict(12)
        )
        self.assertTrue(np.isfinite(prediction.upper_forecast["a"]).all())
        margin_b = (prediction.upper_forecast - prediction.forecast)["b"]
        self.assertTrue((margin_b.dropna() == 0).all())


if __name__ == "__main__":
    unittest.main()
