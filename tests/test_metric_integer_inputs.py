"""Integer inputs must not wrap around during forecast evaluation."""
import unittest

import numpy as np
import pandas as pd

from autots.evaluator.metrics import full_metric_evaluation
from autots.models.basics import LastValueNaive


class TestMetricIntegerInputs(unittest.TestCase):
    def test_integer_and_mixed_inputs_match_float_evaluation(self):
        for dtype, value in (
            (np.uint8, 255), (np.int8, 100), (np.int16, 300),
            (np.int32, 50000), (np.int64, 2**32),
        ):
            for actual_type, forecast_type in (
                (dtype, dtype), (dtype, float), (float, dtype), (float, float),
            ):
                for reverse in (False, True):
                    with self.subTest(dtype=dtype, actual_type=actual_type,
                                      forecast_type=forecast_type, reverse=reverse):
                        actual = np.full((3, 1), 0 if reverse else value, dtype=actual_type)
                        forecast = np.full((3, 1), value if reverse else 0, dtype=forecast_type)
                        lower = np.zeros((3, 1), dtype=dtype)
                        upper = np.full((3, 1), value, dtype=dtype)
                        train = np.array([[3], [2], [1]], dtype=dtype)
                        inputs = (actual, forecast, upper, lower, train)
                        saved = tuple(array.copy() for array in inputs)

                        result = full_metric_evaluation(*inputs, prediction_interval=0.9)
                        expected = full_metric_evaluation(
                            *(array.astype(float) for array in inputs), prediction_interval=0.9
                        )

                        pd.testing.assert_frame_equal(result, expected)
                        for array, original in zip(inputs, saved):
                            np.testing.assert_array_equal(array, original)

    def test_uint8_and_half_precision_errors_do_not_overflow(self):
        actual = np.full((3, 1), 255, dtype=np.uint8)
        forecast = np.full((3, 1), -512, dtype=np.float16)
        result = full_metric_evaluation(
            actual, forecast, forecast, forecast, np.arange(3).reshape(-1, 1), 0.9
        )
        for metric in ('mae', 'rmse', 'spl'):
            self.assertAlmostEqual(result.loc[metric, 0], 767)

    def test_large_integer_differences_are_taken_before_rounding(self):
        for dtype, forecast_dtype, base in (
            (np.int64, np.int64, 2**53),
            (np.uint64, np.uint64, 2**53),
            (np.uint64, np.int64, 2**53),
            (np.uint64, np.uint64, 2**64 - 2),
        ):
            with self.subTest(dtype=dtype, forecast_dtype=forecast_dtype, base=base):
                actual = np.full((3, 1), base, dtype=dtype)
                forecast = np.full((3, 1), base + 1, dtype=forecast_dtype)
                train = np.arange(3).reshape(-1, 1)
                result = full_metric_evaluation(
                    actual, forecast, forecast, forecast, train, 0.9
                )
                self.assertEqual(result.loc['mae', 0], 1)
                self.assertEqual(result.loc['rmse', 0], 1)
                self.assertEqual(result.loc['spl', 0], 1)
                self.assertEqual(result.loc['containment', 0], 0)
                self.assertEqual(result.loc['wasserstein', 0], 2)

    def test_temporal_metrics_keep_one_count_changes(self):
        base = 2**53
        train = np.array([[base - 2], [base - 1], [base]], dtype=np.int64)
        actual = np.full((3, 1), base + 1, dtype=np.int64)
        forecast = np.full_like(actual, base)
        result = full_metric_evaluation(
            actual, forecast, forecast, forecast, train, 0.9
        )

        self.assertEqual(result.loc['oda', 0], 0)
        self.assertAlmostEqual(result.loc['made', 0], 1 / 3)

    def test_cached_integer_differences_do_not_wrap(self):
        train = np.array([[1], [2], [3]], dtype=np.uint8)
        counts = np.array([[2], [1], [0]], dtype=np.uint8)
        last = train[-1:]
        cached = np.diff(np.concatenate([last, counts]), axis=0)
        inputs = (counts, counts, counts, counts, train, 0.9)
        result = full_metric_evaluation(
            *inputs, last_of_array=last, diff_A=cached, scaler=np.ones(1)
        )

        self.assertEqual(result.loc['made', 0], 0)
        self.assertEqual(result.loc['contour', 0], 1)
        pd.testing.assert_frame_equal(result, full_metric_evaluation(*inputs))

    def test_large_count_steps_preserve_scale_and_smoothness(self):
        for base in (2**53, 2**64 - 3):
            with self.subTest(base=base):
                train = np.array([[base], [base + 1], [base + 2]], dtype=np.uint64)
                forecast = np.array([[base + 1], [base], [base + 1]], dtype=np.uint64)
                actual = forecast + 1
                result = full_metric_evaluation(
                    actual, forecast, forecast, forecast, train, 0.9,
                    cumsum_A=np.nancumsum(actual, axis=0),
                )

                self.assertEqual(result.loc['spl', 0], 1)
                self.assertAlmostEqual(result.loc['smoothness', 0], np.log(2))
                self.assertEqual(result.loc['wasserstein', 0], 2)

    def test_second_differences_preserve_large_integer_steps(self):
        train = np.array([[0], [1], [0]], dtype=np.int64)
        for step, dtype in ((2**53, np.int64), (2**62, np.uint64)):
            with self.subTest(step=step, dtype=dtype):
                actual = np.array([[step], [2 * step]], dtype=dtype)
                forecast = np.array([[step], [2 * step + 1]], dtype=dtype)
                result = full_metric_evaluation(
                    actual, forecast, forecast, forecast, train, 0.9
                )

                self.assertAlmostEqual(result.loc['smoothness', 0], np.log(2))
                self.assertEqual(result.loc['made', 0], 0.5)
                self.assertEqual(result.loc['dwd', 0], 0.5)

    def test_cached_float_steps_with_integer_training_data(self):
        train = np.array([[1], [2], [3]], dtype=np.uint8)
        values = np.full((3, 1), 2**30, dtype=np.float32)
        last = train[-1:]
        cached = np.diff(np.concatenate([last, values]), axis=0)
        inputs = (values, values, values, values, train, 0.9)
        result = full_metric_evaluation(*inputs, last_of_array=last, diff_A=cached)

        self.assertEqual(result.loc['made', 0], 0)
        self.assertEqual(result.loc['dwd', 0], 0)
        pd.testing.assert_frame_equal(result, full_metric_evaluation(*inputs))

    def test_mixed_inputs_share_the_same_training_anchor(self):
        base = 2**53
        train = np.array([[base - 1], [base], [base + 1]], dtype=np.int64)
        counts = np.full((3, 1), base, dtype=np.uint64)
        values = counts.astype(np.float64)
        for actual, forecast in ((counts, values), (values, counts)):
            with self.subTest(dtype=actual.dtype):
                result = full_metric_evaluation(
                    actual, forecast, forecast, forecast, train, 0.9
                )
                self.assertEqual(result.loc['made', 0], 0)
                self.assertEqual(result.loc['dwd', 0], 0)
                self.assertEqual(result.loc['oda', 0], 1)

    def test_mixed_counts_and_floats_use_consistent_precision(self):
        counts = np.array([[2**30], [1], [2**30]], dtype=np.uint32)
        values = counts.astype(np.float32)
        for actual, forecast, train_dtype in (
            (counts, values, np.float32),
            (values, counts, np.float32),
            (values, values.astype(np.float64), np.uint32),
        ):
            with self.subTest(actual=actual.dtype, forecast=forecast.dtype):
                train = np.array([[1], [2], [3]], dtype=train_dtype)
                result = full_metric_evaluation(
                    actual, forecast, forecast, forecast, train, 0.9,
                    cumsum_A=np.nancumsum(actual, axis=0),
                )
                for metric in ('made', 'dwd', 'wasserstein'):
                    self.assertEqual(result.loc[metric, 0], 0)

    @unittest.skipUnless(
        np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant,
        "longdouble has no extra precision on this platform",
    )
    def test_integer_differences_retain_extended_precision(self):
        counts = np.full((3, 1), 2**53 + 1, dtype=np.int64)
        values = np.full((3, 1), 2**53, dtype=np.longdouble)
        train = np.arange(3).reshape(-1, 1)
        for actual, forecast in ((counts, values), (values, counts)):
            with self.subTest(dtype=actual.dtype):
                result = full_metric_evaluation(
                    actual, forecast, forecast, forecast, train, 0.9
                )
                self.assertEqual(result.loc['mae', 0], 1)
                self.assertEqual(result.loc['rmse', 0], 1)
                self.assertAlmostEqual(result.loc['spl', 0], 1)
                self.assertEqual(result.loc['containment', 0], 0)

    def test_input_dtypes_are_preserved_for_custom_metrics(self):
        for dtype in (np.uint8, np.int64, np.float32, np.float64):
            with self.subTest(dtype=dtype):
                captured = []

                def custom_metric(A, F, df_train, prediction_interval,
                                  upper_forecast, lower_forecast):
                    captured.extend(array.dtype for array in
                                    (A, F, df_train, upper_forecast, lower_forecast))
                    return np.zeros(A.shape[1])

                values = np.array([[1], [2], [3]], dtype=dtype)
                full_metric_evaluation(values, values, values, values, values, 0.9,
                                       custom_metric=custom_metric)

                self.assertEqual(captured, [np.dtype(dtype)] * 5)

    def test_integer_naive_forecast_has_hand_computable_errors(self):
        train = pd.DataFrame(np.zeros((12, 1), dtype=np.uint8), columns=['count'],
                             index=pd.date_range('2020-01-01', periods=12))
        prediction = LastValueNaive(frequency='D').fit(train).predict(3)
        actual = pd.DataFrame(np.full((3, 1), 255, dtype=np.uint8), columns=train.columns,
                              index=prediction.forecast.index)

        prediction.evaluate(actual, df_train=train)

        self.assertEqual(prediction.per_series_metrics.loc['mae', 'count'], 255)
        self.assertEqual(prediction.per_series_metrics.loc['rmse', 'count'], 255)
        self.assertEqual(prediction.per_series_metrics.loc['smape', 'count'], 200)
        self.assertEqual(prediction.forecast['count'].dtype, np.dtype(np.uint8))

    def test_time_values_are_not_silently_treated_as_integer_counts(self):
        for dtype in ('timedelta64[D]', 'datetime64[D]'):
            with self.subTest(dtype=dtype):
                values = np.array([[1], [2], [3]], dtype=dtype)
                with self.assertRaises(TypeError):
                    full_metric_evaluation(values, values, values, values, values, 0.9)


if __name__ == '__main__':
    unittest.main()
