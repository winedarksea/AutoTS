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
        for dtype, base in ((np.int64, 2**53), (np.uint64, 2**64 - 2)):
            with self.subTest(dtype=dtype):
                actual = np.full((3, 1), base, dtype=dtype)
                forecast = np.full((3, 1), base + 1, dtype=dtype)
                train = np.arange(3).reshape(-1, 1)
                result = full_metric_evaluation(
                    actual, forecast, forecast, forecast, train, 0.9
                )
                self.assertEqual(result.loc['mae', 0], 1)
                self.assertEqual(result.loc['rmse', 0], 1)
                self.assertEqual(result.loc['spl', 0], 1)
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
