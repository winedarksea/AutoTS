"""Focused checks for Motif and percentile behavior at small edge cases."""

import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd

from autots.models.basics import (
    BallTreeMultivariateMotif,
    MetricMotif,
    Motif,
    inverse_distance_weights,
    looped_motif,
)
from autots.tools.percentile import nan_percentile, trimmed_mean
from autots.tools.window_functions import chunk_reshape


class TestMotifEdgeCases(unittest.TestCase):
    def test_inverse_distance_weights_favor_closer_matches_by_column(self):
        distances = np.array([[0.0, 1.0], [1.0, 0.0], [3.0, 3.0]])

        weights = inverse_distance_weights(distances)

        self.assertGreater(weights[0, 0], weights[1, 0])
        self.assertGreater(weights[1, 1], weights[0, 1])
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue((weights.sum(axis=0) > 0).all())

    def test_inverse_distance_weights_use_equal_weights_for_all_infinite(self):
        weights = inverse_distance_weights(np.array([[np.inf, 2.0], [np.inf, 4.0]]))

        np.testing.assert_array_equal(weights[:, 0], [1.0, 1.0])
        self.assertGreater(weights[0, 1], weights[1, 1])

    def test_nan_percentile_masks_all_nan_columns(self):
        values = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            actual = nan_percentile(values, q=50)
            expected = np.nanpercentile(values, q=50, axis=0)

        np.testing.assert_allclose(actual, expected)

    def test_trimmed_mean_retains_at_least_one_value_for_short_history(self):
        values = np.array([[1.0, 10.0], [2.0, 20.0], [100.0, 30.0]])

        actual = trimmed_mean(values, percent=0.4, axis=0)

        np.testing.assert_allclose(actual, [2.0, 20.0])

    def test_balltree_multivariate_caps_neighbors_to_available_windows(self):
        frame = pd.DataFrame(
            {"a": np.arange(8, dtype=float), "b": np.arange(8, dtype=float) * 2},
            index=pd.date_range("2000-01-01", periods=8, freq="D"),
        )
        for neighbor_count in (1, 20):
            with self.subTest(k=neighbor_count):
                model = BallTreeMultivariateMotif(
                    window=3,
                    point_method="weighted_mean",
                    distance_metric="euclidean",
                    k=neighbor_count,
                )

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    prediction = model.fit(frame).predict(3)

                self.assertEqual(model.windows.shape[1], min(neighbor_count, 6))
                self.assertEqual(prediction.forecast.shape, (3, 2))
                self.assertTrue(np.isfinite(prediction.forecast.to_numpy()).all())

                candidate_windows = chunk_reshape(
                    frame.to_numpy(dtype=np.float32), window_size=6
                )[:, :3]
                future_query = frame.iloc[-3:].to_numpy().T
                distances = np.sqrt(
                    (
                        (candidate_windows[:, None, :] - future_query[None, :, :]) ** 2
                    ).sum(axis=2)
                )
                selected_distances = distances[
                    model.windows.T, np.arange(frame.shape[1])[None, :]
                ]
                self.assertTrue(
                    (np.diff(selected_distances, axis=0) >= 0).all(),
                    "each series' selected windows should stay in nearest-first order",
                )

    def test_metric_motif_matches_per_series_reference_with_large_k(self):
        values = np.array(
            [
                [0, 7, 10],
                [1, 7, 12],
                [0, 7, 9],
                [4, 7, 15],
                [2, 7, 11],
                [8, 7, 20],
                [3, 7, 10],
                [6, 7, 18],
                [1, 7, 8],
                [9, 7, 19],
                [5, 7, 13],
                [2, 7, 7],
                [7, 7, 17],
                [4, 7, 12],
            ],
            dtype=float,
        )
        frame = pd.DataFrame(
            values,
            columns=["series_z", "constant", "series_a"],
            index=pd.date_range("2000-01-01", periods=len(values), freq="D"),
        )
        window_size = 3
        forecast_length = 5
        requested_k = 50
        model = MetricMotif(
            window=window_size,
            point_method="weighted_mean",
            distance_metric="mae",
            k=requested_k,
        )

        actual = model.fit(frame).predict(forecast_length).forecast.to_numpy()

        # Mirror each series' candidate ranking and the established end-fill rule.
        n_tail = min(window_size, forecast_length)
        history_windows = np.lib.stride_tricks.sliding_window_view(
            values[:-n_tail], window_size, axis=0
        )
        last_window = values[-window_size:].T
        scores = np.mean(np.abs(history_windows - last_window), axis=2)
        effective_k = min(requested_k, scores.shape[0])
        neighbor_indices = np.argpartition(scores, effective_k - 1, axis=0)[
            :effective_k
        ]
        future_positions = (
            neighbor_indices[None, :, :]
            + np.arange(forecast_length)[:, None, None]
            + window_size
        )
        future_positions = np.where(
            future_positions >= len(values), -1, future_positions
        )
        result_windows = values[
            np.transpose(future_positions, (1, 0, 2)),
            np.arange(values.shape[1])[None, None, :],
        ]
        neighbor_distances = np.take_along_axis(scores, neighbor_indices, axis=0)
        weights = inverse_distance_weights(neighbor_distances)
        expected = np.average(
            result_windows,
            axis=0,
            weights=np.broadcast_to(weights[:, None, :], result_windows.shape),
        )

        np.testing.assert_allclose(actual, expected)

    def test_multivariate_motif_reuses_sampled_candidate_windows(self):
        values = np.arange(120, dtype=float).reshape(24, 5)
        frame = pd.DataFrame(
            values, index=pd.date_range("2000-01-01", periods=len(values), freq="D")
        )
        window_size = 3
        forecast_length = 4
        sample_size = 13
        model = Motif(
            window=window_size,
            max_windows=sample_size,
            k=3,
            multivariate=True,
        )
        windows = np.lib.stride_tricks.sliding_window_view(
            values, window_size + forecast_length, axis=0
        ).reshape(-1, window_size + forecast_length)
        sample = np.random.default_rng(model.random_seed).integers(
            0, len(windows), size=sample_size
        )

        with patch("autots.models.basics.looped_motif", wraps=looped_motif) as forecast:
            model.fit(frame).predict(forecast_length)

        self.assertEqual(forecast.call_count, frame.shape[1])
        shared_windows = forecast.call_args_list[0].kwargs["Xa"]
        np.testing.assert_array_equal(shared_windows, windows[sample])
        for call in forecast.call_args_list:
            self.assertIs(call.kwargs["Xa"], shared_windows)

    def test_looped_motif_kdtree_and_cdist_weighted_predictions_match(self):
        windows_with_futures = np.array(
            [
                [0.0, 0.0, 10.0, 11.0],
                [1.0, 0.0, 20.0, 21.0],
                [2.0, 1.0, 30.0, 29.0],
            ]
        )
        query = np.array([[0.5, 0.0]])
        common = dict(
            Xa=windows_with_futures,
            Xb=query,
            name="series",
            window=2,
            k=10,
            point_method="weighted_mean",
            prediction_interval=0.8,
        )

        tree_result = looped_motif(distance_metric="kdtree", **common)
        cdist_result = looped_motif(distance_metric="euclidean", **common)

        for tree_values, cdist_values in zip(tree_result, cdist_result):
            np.testing.assert_allclose(tree_values.to_numpy(), cdist_values.to_numpy())


if __name__ == "__main__":
    unittest.main()
