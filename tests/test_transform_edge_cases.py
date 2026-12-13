import unittest

import numpy as np
import pandas as pd

from autots.tools.impute import FillNA
from autots.tools.transform import (
    CenterSplit,
    DifferencedTransformer,
    Discretize,
    LocalLinearTrend,
    PCA,
    RollingMeanTransformer,
)


class TestTransformEdgeCases(unittest.TestCase):
    def test_rolling_mean_inverse_restores_arithmetic_forecast(self):
        index = pd.date_range("2020-01-01", periods=12, freq="D")
        history = pd.DataFrame({"value": np.arange(1.0, 13.0)}, index=index)
        future_index = pd.date_range(index[-1] + pd.Timedelta(days=1), periods=4)
        future_values = pd.DataFrame(
            {"value": [13.0, 14.0, 15.0, 16.0]}, index=future_index
        )

        transformer = RollingMeanTransformer(window=3, fixed=False)
        transformed_history = transformer.fit_transform(history)
        combined = pd.concat([history, future_values])
        transformed_combined = combined.rolling(3, min_periods=1).mean()

        recovered_history = transformer.inverse_transform(
            transformed_history, trans_method="original"
        )
        recovered_future = transformer.inverse_transform(transformed_combined.tail(4))

        np.testing.assert_allclose(recovered_history, history)
        np.testing.assert_allclose(recovered_future, future_values)

    def test_rolling_mean_inverse_handles_window_longer_than_history(self):
        history = pd.DataFrame(
            {"value": [1.0, 2.0, 3.0, 4.0, 5.0]},
            index=pd.date_range("2020-01-01", periods=5, freq="D"),
        )
        future = pd.DataFrame(
            {"value": [6.0, 7.0, 8.0]},
            index=pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=3),
        )
        for method in ("arithmetic", "geometric"):
            transformer = RollingMeanTransformer(
                window=6, fixed=False, mean_type=method
            )
            transformer.fit(history)
            combined = pd.concat([history, future])
            if method == "geometric":
                means = np.exp(np.log(combined).rolling(6, min_periods=1).mean())
            else:
                means = combined.rolling(6, min_periods=1).mean()
            np.testing.assert_allclose(
                transformer.inverse_transform(means.tail(3)), future
            )

    def test_geometric_rolling_mean_inverse_handles_positive_values(self):
        history = pd.DataFrame(
            {"value": np.arange(1.0, 11.0)},
            index=pd.date_range("2020-01-01", periods=10, freq="D"),
        )
        future = pd.DataFrame(
            {"value": [11.0, 12.0, 13.0]},
            index=pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=3),
        )
        transformer = RollingMeanTransformer(
            window=3, fixed=False, mean_type="geometric"
        )
        transformed_history = transformer.fit_transform(history)
        combined = pd.concat([history, future])
        means = np.exp(np.log(combined).rolling(3, min_periods=1).mean())
        np.testing.assert_allclose(
            transformer.inverse_transform(transformed_history, trans_method="original"),
            history,
        )
        np.testing.assert_allclose(transformer.inverse_transform(means.tail(3)), future)

    def test_discretize_preserves_missing_observations(self):
        training = pd.DataFrame({"value": [1.0, np.nan, 3.0, 4.0]})
        for method in ("center", "lower", "upper"):
            with self.subTest(method=method):
                transformer = Discretize(discretization=method, n_bins=2, nan_flag=True)
                transformed_training = transformer.fit_transform(training)
                transformed_future = transformer.transform(
                    pd.DataFrame({"value": [np.nan, 2.0]})
                )
                self.assertTrue(np.isnan(transformed_training.iloc[1, 0]))
                self.assertTrue(np.isnan(transformed_future.iloc[0, 0]))

    def test_discretize_uses_learned_edges_and_clips_out_of_range_values(self):
        training = pd.DataFrame({"x": np.arange(101.0)})
        future = pd.DataFrame({"x": [-1.0, 19.0, 20.0, 21.0, 101.0]})
        for method, expected in (
            ("lower", [0, 0, 20, 20, 80]),
            ("upper", [20, 20, 20, 40, 100]),
        ):
            transformer = Discretize(discretization=method, n_bins=5)
            trained = transformer.fit_transform(training)
            pd.testing.assert_frame_equal(trained, transformer.transform(training))
            np.testing.assert_allclose(transformer.transform(future)["x"], expected)

    def test_all_sklearn_imputers_are_isolated_from_all_nan_series(self):
        live_only = pd.DataFrame({7: [1.0, np.nan, 3.0], "b": [2.0, 4.0, np.nan]})
        with_empty = live_only.copy()
        with_empty.insert(1, "empty", np.nan)
        for method in ("IterativeImputer", "IterativeImputerExtraTrees", "KNNImputer"):
            with self.subTest(method=method):
                live_result = FillNA(live_only, method=method)
                full_result = FillNA(with_empty, method=method)
                pd.testing.assert_index_equal(full_result.columns, with_empty.columns)
                pd.testing.assert_frame_equal(
                    full_result[live_only.columns], live_result
                )
                self.assertTrue(live_result.notna().all().all())
                self.assertTrue(full_result["empty"].isna().all())

    def test_differenced_transformer_round_trips_original_and_partial_forecast(self):
        history = pd.DataFrame(
            {"a": np.arange(1.0, 15.0), "b": np.arange(101.0, 115.0)},
            index=pd.date_range("2020-01-01", periods=14, freq="D"),
        )
        for lag in (2, 7):
            with self.subTest(lag=lag):
                transformer = DifferencedTransformer(lag=lag, fill="zero")
                transformed = transformer.fit_transform(history)
                np.testing.assert_allclose(
                    transformer.inverse_transform(transformed, trans_method="original"),
                    history,
                )
                future = pd.DataFrame(
                    {"a": [15.0, 16.0, 17.0], "b": [115.0, 116.0, 117.0]},
                    index=pd.date_range(
                        history.index[-1] + pd.Timedelta(days=1), periods=3
                    ),
                )
                combined = pd.concat([history, future])
                future_differences = combined.diff(lag).tail(len(future))
                np.testing.assert_allclose(
                    transformer.inverse_transform(future_differences), future
                )
                reordered = future_differences[history.columns[::-1]]
                np.testing.assert_allclose(
                    transformer.inverse_transform(reordered),
                    future[history.columns[::-1]],
                )

    def test_differenced_transformer_rejects_lag_longer_than_history(self):
        history = pd.DataFrame({"value": [1.0, 2.0, 3.0]})
        with self.assertRaisesRegex(ValueError, "cannot exceed fitted history"):
            DifferencedTransformer(lag=7).fit(history)

    def test_macro_micro_transformers_round_trip_integer_labels(self):
        index = pd.date_range("2020-01-01", periods=12, freq="D")
        history = pd.DataFrame(
            np.arange(24.0).reshape(12, 2) + 1,
            index=index,
            columns=[10, 20],
        )
        for transformer in (
            RollingMeanTransformer(window=3, macro_micro=True),
            LocalLinearTrend(rolling_window=3, n_future=2, macro_micro=True),
            CenterSplit(center="zero"),
        ):
            with self.subTest(transformer=type(transformer).__name__):
                transformed = transformer.fit_transform(history)
                recovered = transformer.inverse_transform(transformed)
                self.assertEqual(recovered.columns.tolist(), history.columns.tolist())
                np.testing.assert_allclose(recovered, history)

    def test_short_local_linear_trend_has_finite_output(self):
        history = pd.DataFrame(
            {"value": [1.0, 2.0, 4.0, 8.0]},
            index=pd.date_range("2020-01-01", periods=4, freq="D"),
        )
        transformer = LocalLinearTrend(rolling_window=0.05, n_future=1)
        transformed = transformer.fit_transform(history)
        self.assertTrue(np.isfinite(transformed.to_numpy()).all())
        future = pd.DataFrame(
            {"value": [0.0]}, index=pd.date_range("2020-01-05", periods=1)
        )
        self.assertTrue(np.isfinite(transformer.inverse_transform(future)).all().all())

    def test_pca_transform_uses_new_forecast_dates(self):
        index = pd.date_range("2020-01-01", periods=8, freq="D")
        history = pd.DataFrame(np.arange(24.0).reshape(8, 3), index=index)
        transformer = PCA(n_components=None).fit(history)
        future_index = pd.date_range(index[-1] + pd.Timedelta(days=1), periods=2)
        future = history.tail(2).set_axis(future_index)
        transformed = transformer.transform(future)
        self.assertTrue(transformed.index.equals(future_index))


if __name__ == "__main__":
    unittest.main()
