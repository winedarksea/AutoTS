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
        {
            "a": 500 + cycle + rng.normal(0, noise, rows),
            "b": 5 + rng.normal(0, noise, rows),
        },
        index=index,
    )


class TestSeasonalNaiveInterval(unittest.TestCase):
    def test_margin_matches_seasonal_error_and_stays_flat_when_stationary(self):
        df = seasonal_frame()
        model = SeasonalNaive(
            frequency="h",
            prediction_interval=0.8,
            lag_1=24,
            interval_method="seasonal_residual",
        ).fit(df)
        prediction = model.predict(48)
        margin = (prediction.upper_forecast - prediction.forecast)["a"].to_numpy()
        # difference of two noisy points: sd = sqrt(2) * noise; 80% central z = 1.2816
        np.testing.assert_allclose(margin[:24], 1.2816 * np.sqrt(2), rtol=0.1)
        # a 2-season difference of stationary noise has the same spread as a 1-season one
        np.testing.assert_allclose(margin[24:], margin[:24], rtol=0.1)
        np.testing.assert_allclose(
            (prediction.forecast - prediction.lower_forecast).to_numpy(),
            (prediction.upper_forecast - prediction.forecast).to_numpy(),
        )

    def test_interval_covers_about_the_requested_share(self):
        df = seasonal_frame(seed=1)
        train, test = df.iloc[:-24], df.iloc[-24:]
        prediction = (
            SeasonalNaive(
                frequency="h",
                prediction_interval=0.8,
                lag_1=24,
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

    def test_long_horizon_coverage_near_requested_on_stationary_series(self):
        # z * sqrt(k) * std widened every season and covered ~99% by season 5
        rows, season, horizon = 24 * 120, 24, 24 * 6
        covered = []
        for seed in range(5):
            df = seasonal_frame(rows=rows, seed=seed)
            train, test = df.iloc[:-horizon], df.iloc[-horizon:]
            prediction = (
                SeasonalNaive(
                    frequency="h",
                    prediction_interval=0.8,
                    lag_1=season,
                    interval_method="seasonal_residual",
                )
                .fit(train)
                .predict(horizon)
            )
            last_seasons = slice(horizon - 2 * season, horizon)
            covered.append(
                (
                    (test.to_numpy() >= prediction.lower_forecast.to_numpy())
                    & (test.to_numpy() <= prediction.upper_forecast.to_numpy())
                )[last_seasons].mean()
            )
        self.assertAlmostEqual(float(np.mean(covered)), 0.8, delta=0.06)

    def test_margin_widens_on_a_random_walk(self):
        rng = np.random.default_rng(3)
        rows = 24 * 60
        index = pd.date_range("2024-01-01", periods=rows, freq="h")
        df = pd.DataFrame({"walk": np.cumsum(rng.normal(0, 1, rows))}, index=index)
        prediction = (
            SeasonalNaive(frequency="h", lag_1=24, interval_method="seasonal_residual")
            .fit(df)
            .predict(24 * 4)
        )
        margin = (prediction.upper_forecast - prediction.forecast)["walk"].to_numpy()
        self.assertGreater(margin[-1], margin[0] * 1.5)
        self.assertTrue((np.diff(margin[::24]) >= 0).all())

    def test_short_history_reuses_largest_available_season_and_lag_one_is_fast(self):
        df = seasonal_frame(rows=24 * 3)
        prediction = (
            SeasonalNaive(frequency="h", lag_1=24, interval_method="seasonal_residual")
            .fit(df)
            .predict(24 * 5)
        )
        margin = (prediction.upper_forecast - prediction.forecast).to_numpy()
        self.assertTrue(np.isfinite(margin).all())
        np.testing.assert_allclose(margin[-24:], margin[24:48])
        lag_one = (
            SeasonalNaive(frequency="h", lag_1=1, interval_method="seasonal_residual")
            .fit(seasonal_frame(rows=2000))
            .predict(900)
        )
        lag_one_margin = (lag_one.upper_forecast - lag_one.forecast).to_numpy()
        self.assertTrue(np.isfinite(lag_one_margin).all())
        self.assertTrue(
            (lag_one.lower_forecast.to_numpy() <= lag_one.forecast.to_numpy()).all()
        )

    def test_much_tighter_than_the_default_on_seasonal_data(self):
        df = seasonal_frame()
        default = SeasonalNaive(frequency="h", prediction_interval=0.8, lag_1=24).fit(
            df.copy()
        )
        residual = SeasonalNaive(
            frequency="h",
            prediction_interval=0.8,
            lag_1=24,
            interval_method="seasonal_residual",
        ).fit(df.copy())
        width = lambda p: (p.upper_forecast - p.lower_forecast)[
            "a"
        ].mean()  # noqa: E731
        self.assertLess(width(residual.predict(24)) * 3, width(default.predict(24)))

    def test_default_parameters_are_unchanged(self):
        self.assertEqual(
            SeasonalNaive(lag_1=7).get_params(),
            {"method": "lastvalue", "lag_1": 7, "lag_2": None},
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
