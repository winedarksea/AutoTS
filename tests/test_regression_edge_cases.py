"""Focused regression checks for recent sklearn and Cassandra edge fixes."""

import unittest

import numpy as np
import pandas as pd

from autots.models.cassandra import Cassandra
from autots.models.sklearn import (
    MultivariateRegression,
    PreprocessingRegression,
    RollingRegression,
    WindowRegression,
)


def small_panel(rows=8):
    return pd.DataFrame(
        {
            "series_a": np.arange(rows, dtype=float) + 1,
            "series_b": np.arange(rows, dtype=float) + 10,
        },
        index=pd.date_range("2000-01-01", periods=rows, freq="D"),
    )


class TestRegressionEdgeCases(unittest.TestCase):
    def test_window_regression_clips_shorter_direct_horizon_and_rejects_longer(self):
        model = WindowRegression(
            forecast_length=4,
            window_size=20,
            input_dim="multivariate",
            output_dim="forecast_length",
            regression_model={"model": "DecisionTree", "model_params": {}},
            n_jobs=1,
        ).fit(small_panel())

        self.assertEqual(model.predict(2, just_point_forecast=True).shape, (2, 2))
        with self.assertRaisesRegex(ValueError, "cannot predict 6 steps"):
            model.predict(6, just_point_forecast=True)

    def test_multivariate_direct_output_preserves_unsorted_column_order(self):
        data = small_panel(rows=5).rename(
            columns={"series_a": "z_series", "series_b": "a_series"}
        )
        model = WindowRegression(
            forecast_length=3,
            window_size=2,
            input_dim="multivariate",
            output_dim="forecast_length",
            regression_model={"model": "DecisionTree", "model_params": {}},
            n_jobs=1,
        ).fit(data)
        # One training example forces the tree to return the final three rows.
        expected = data.iloc[2:4].to_numpy()
        forecast = model.predict(2, just_point_forecast=True)

        np.testing.assert_array_equal(forecast.to_numpy(), expected)
        self.assertEqual(list(forecast.columns), list(data.columns))

    def test_shorter_direct_horizon_keeps_user_regressor_width(self):
        data = small_panel(rows=10)
        regressors = pd.DataFrame(
            {
                "reg_a": np.arange(15, dtype=float),
                "reg_b": np.arange(15, dtype=float) ** 2,
            },
            index=pd.date_range("2000-01-01", periods=15, freq="D"),
        )
        model = WindowRegression(
            forecast_length=3,
            window_size=2,
            input_dim="univariate",
            output_dim="forecast_length",
            regression_type="User",
            regression_model={"model": "DecisionTree", "model_params": {}},
            n_jobs=1,
        ).fit(data, future_regressor=regressors.reindex(data.index))

        forecast = model.predict(
            2, future_regressor=regressors, just_point_forecast=True
        )

        self.assertEqual(forecast.shape, (2, 2))
        self.assertTrue(np.isfinite(forecast.to_numpy()).all())

    def test_preprocessing_regression_short_history_without_datepart(self):
        model = PreprocessingRegression(
            forecast_length=3,
            window_size=20,
            max_history=8,
            one_step=False,
            datepart_method=None,
            transformation_dict={"fillna": "ffill", "transformations": {}},
            regression_model={"model": "DecisionTree", "model_params": {}},
            n_jobs=1,
        ).fit(small_panel())

        forecast = model.predict(just_point_forecast=True)
        self.assertEqual(model.window_size, 5)
        np.testing.assert_array_equal(model.X[:, -1], np.repeat([1, 2, 3], [6, 4, 2]))
        np.testing.assert_array_equal(model.Y[-2:], small_panel().iloc[-1])
        self.assertEqual(forecast.shape, (3, 2))
        self.assertTrue(np.isfinite(forecast.to_numpy()).all())

    def test_preprocessing_single_training_window_and_constant_features(self):
        for one_step, horizon in ((False, 1), (True, 3), (False, 10)):
            with self.subTest(one_step=one_step, horizon=horizon):
                history = small_panel().iloc[:, :1]
                model = PreprocessingRegression(
                    forecast_length=horizon,
                    window_size=50,
                    max_history=5,
                    one_step=one_step,
                    normalize_window=True,
                    datepart_method="simple",
                    transformation_dict={"fillna": "ffill", "transformations": {}},
                    regression_model={"model": "DecisionTree", "model_params": {}},
                    n_jobs=1,
                ).fit(history)
                self.assertEqual(model.Y[-1], history.iloc[-1, 0])
                forecast = model.predict(just_point_forecast=True)
                self.assertEqual(forecast.shape, (horizon, 1))
                self.assertTrue(np.isfinite(forecast.to_numpy()).all())

    def test_cassandra_caps_trend_window_to_short_history(self):
        model = Cassandra(trend_window=364)
        residuals = np.arange(8, dtype=float).reshape(-1, 1)

        trend, slope, intercept = model.rolling_trend(
            residuals, np.arange(residuals.shape[0], dtype=float)
        )

        self.assertEqual(trend.shape, residuals.shape)
        self.assertTrue(np.isfinite(trend).all())
        self.assertEqual(slope.shape, residuals.shape)
        self.assertEqual(intercept.shape, residuals.shape)

    def test_fastica_uses_supported_whitening_mode(self):
        transformer = RollingRegression(x_transform="FastICA")._x_transformer()
        self.assertEqual(transformer.whiten, "unit-variance")

    def test_poisson_synthetic_targets_remain_nonnegative(self):
        model = MultivariateRegression(
            regression_model={"model": "PoissonRegresssion", "model_params": {}},
            synthetic_boundary_ratio=0.5,
            random_seed=1,
        )
        model.X = pd.DataFrame(np.arange(20, dtype=float).reshape(10, 2))
        model.Y = np.arange(10, dtype=float).reshape(10, 1) + 1

        model._augment_with_synthetic_bounds()

        augmented_targets = np.asarray(model.Y)
        self.assertTrue((augmented_targets[:2] >= 0).all())
        np.testing.assert_array_equal(augmented_targets[2:, 0], np.arange(10) + 1)
        self.assertEqual(len(model.Y), len(model.X))


if __name__ == "__main__":
    unittest.main()
