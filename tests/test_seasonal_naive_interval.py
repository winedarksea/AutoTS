# -*- coding: utf-8 -*-
"""SeasonalNaive's opt-in interval from its own seasonal errors."""
import unittest
import warnings

import numpy as np
import pandas as pd

from autots.models.basics import SeasonalNaive, seasonal_difference_margin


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

    def test_series_without_differences_takes_the_default_interval(self):
        df = seasonal_frame(rows=72)
        df["b"] = np.nan
        df.iloc[-2:, 1] = [3.0, 4.0]
        residual = (
            SeasonalNaive(frequency="h", lag_1=24, interval_method="seasonal_residual")
            .fit(df)
            .predict(12)
        )
        default = SeasonalNaive(frequency="h", lag_1=24).fit(df).predict(12)
        self.assertTrue(np.isfinite(residual.upper_forecast["a"]).all())
        # 'a' keeps its own seasonal margin, 'b' falls back to inferred_normal
        self.assertFalse(
            np.allclose(residual.upper_forecast["a"], default.upper_forecast["a"])
        )
        pd.testing.assert_series_equal(
            residual.upper_forecast["b"], default.upper_forecast["b"]
        )
        pd.testing.assert_series_equal(
            residual.lower_forecast["b"], default.lower_forecast["b"]
        )

    def test_lag_at_least_history_uses_default_interval_not_a_clamped_lag(self):
        # lag 12 on 10 rows: no pair spans a season, so no seasonal margin exists
        df = seasonal_frame(rows=10)
        residual = (
            SeasonalNaive(lag_1=12, interval_method="seasonal_residual")
            .fit(df)
            .predict(15)
        )
        default = SeasonalNaive(lag_1=12).fit(df).predict(15)
        pd.testing.assert_frame_equal(residual.upper_forecast, default.upper_forecast)
        pd.testing.assert_frame_equal(residual.lower_forecast, default.lower_forecast)

    def test_mean_and_median_fit_leave_the_callers_index_alone(self):
        df = seasonal_frame(rows=24 * 5)
        original_index = df.index.copy()
        for method in ("mean", "median"):
            SeasonalNaive(frequency="h", method=method, lag_1=24, lag_2=7).fit(df)
            pd.testing.assert_index_equal(df.index, original_index)


if __name__ == "__main__":
    unittest.main()


class TestSeasonalNaiveSearchOffersResidualInterval(unittest.TestCase):
    def test_get_new_params_offers_seasonal_residual_and_omits_default_key(self):
        import random

        random.seed(0)
        draws = [SeasonalNaive().get_new_params() for _ in range(200)]
        with_key = [d for d in draws if 'interval_method' in d]
        self.assertTrue(with_key)
        self.assertTrue(len(with_key) < len(draws))
        self.assertTrue(
            all(d['interval_method'] == 'seasonal_residual' for d in with_key)
        )
        # a drawn row constructs and round-trips its own params
        model = SeasonalNaive(**with_key[0])
        self.assertEqual(model.get_params()['interval_method'], 'seasonal_residual')


class TestSeasonalResidualMarginGaps(unittest.TestCase):
    def test_leading_nan_season_borrows_margin_from_smaller_season(self):
        # k=2 has no differences (only 2 usable rows), so it must not collapse to 0
        values = np.array([[np.nan], [np.nan], [1.0], [2.0], [3.0], [4.0]])
        margin = seasonal_difference_margin(
            values, lag=2, forecast_length=4, prediction_interval=0.9
        )[:, 0]
        self.assertTrue((margin > 0).all())
        self.assertTrue((np.diff(margin) >= 0).all())
        np.testing.assert_allclose(margin, [2.0, 2.0, 2.0, 2.0])

    def test_all_nan_series_gets_nan_and_leaves_other_series_unchanged(self):
        rng = np.random.default_rng(4)
        series_a = rng.normal(0, 1, (60, 1))
        with_empty = np.hstack([series_a, np.full((60, 1), np.nan)])
        alone = seasonal_difference_margin(
            series_a, lag=3, forecast_length=12, prediction_interval=0.8
        )
        together = seasonal_difference_margin(
            with_empty, lag=3, forecast_length=12, prediction_interval=0.8
        )
        self.assertTrue(np.isfinite(alone).all())
        self.assertTrue((alone > 0).all())
        np.testing.assert_allclose(together[:, 0], alone[:, 0])
        # NaN tells predict to substitute the default interval for that series
        self.assertTrue(np.isnan(together[:, 1]).all())

    def test_single_row_history_gives_nan_margin_without_error(self):
        margin = seasonal_difference_margin(
            np.array([[5.0]]), lag=2, forecast_length=3, prediction_interval=0.9
        )
        self.assertTrue(np.isnan(margin).all())
        self.assertEqual(margin.shape, (3, 1))

    def test_single_row_history_predicts_finite_interval(self):
        df = pd.DataFrame(
            {"a": [3.0]},
            index=pd.date_range("2024-01-01", periods=1, freq="h"),
        )
        prediction = (
            SeasonalNaive(lag_1=2, interval_method="seasonal_residual")
            .fit(df)
            .predict(forecast_length=3)
        )
        self.assertTrue(np.isfinite(prediction.upper_forecast.to_numpy()).all())
        self.assertTrue(np.isfinite(prediction.lower_forecast.to_numpy()).all())


class TestNanColumnQuantilePaths(unittest.TestCase):
    """Wide panels use the sort path, tall ones np.nanquantile; both must agree."""

    def test_wide_and_tall_paths_match_reference(self):
        from autots.models.basics import _nan_column_quantile

        rng = np.random.default_rng(0)
        for rows, cols in ((40, 30), (200, 20)):  # sort path, then nanquantile path
            values = np.abs(rng.normal(size=(rows, cols)))
            values[rng.random(values.shape) < 0.1] = np.nan
            values[:, 0] = np.nan  # all-NaN column
            values[1:, 1] = np.nan  # one finite value
            values[0, 2] = np.inf  # infinities are ignored on both paths
            reference_input = np.where(np.isfinite(values), values, np.nan)
            for quantile in (0.1, 0.5, 0.9):
                with self.subTest(rows=rows, quantile=quantile):
                    result = _nan_column_quantile(values, quantile)
                    with np.errstate(all="ignore"), warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        expected = np.nanquantile(reference_input, quantile, axis=0)
                    np.testing.assert_allclose(result, expected, equal_nan=True)
