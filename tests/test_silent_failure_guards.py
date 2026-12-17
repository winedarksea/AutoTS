"""Regression tests for silent-failure fixes: inf inputs, gaps, lengths and metrics."""

import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

from autots import AutoTS
from autots.evaluator import auto_model
from autots.evaluator.anomaly_detector import AnomalyDetector
from autots.evaluator.auto_model import (
    ModelPrediction,
    TemplateEvalObject,
    back_forecast,
    model_forecast,
    validation_aggregation,
)
from autots.evaluator.feature_detector import TimeSeriesFeatureDetector
from autots.evaluator.metrics import mda
from autots.tools.anomaly_utils import detect_anomalies
from autots.tools.shaping import df_cleanup, inverse_mean_weights
from autots.tools.transform import GeneralTransformer


def _weekly_wide_df(n_rows=700, n_series=3, seed=0, period=7, freq="D"):
    rng = np.random.default_rng(seed)
    steps = np.arange(n_rows)
    return pd.DataFrame(
        {
            f"s{i}": 100
            + 6 * np.sin(2 * np.pi * steps / period + i)
            + rng.normal(0, 1, n_rows)
            for i in range(n_series)
        },
        index=pd.date_range("2021-01-01", periods=n_rows, freq=freq),
    )


class TestInfiniteInputs(unittest.TestCase):
    def test_df_cleanup_treats_inf_as_missing(self):
        df = _weekly_wide_df(50)
        df.iloc[10, 0] = np.inf
        df.iloc[20, 1] = -np.inf
        cleaned = df_cleanup(df, frequency="D", verbose=-1)
        self.assertTrue(np.isnan(cleaned.iloc[10, 0]))
        self.assertTrue(np.isnan(cleaned.iloc[20, 1]))
        self.assertEqual(int(cleaned.isna().to_numpy().sum()), 2)
        self.assertTrue(np.isinf(df.iloc[10, 0]), "input must not be mutated")

    def test_general_transformer_fills_inf_like_nan(self):
        with_nan = _weekly_wide_df(50)
        with_nan.iloc[10, 0] = np.nan
        for bad_value in (np.inf, -np.inf):
            with_inf = with_nan.copy()
            with_inf.iloc[10, 0] = bad_value
            for fillna in ("ffill", "mean", "median", "rolling_mean", "linear"):
                with self.subTest(fillna=fillna, bad_value=bad_value):
                    params = dict(
                        fillna=fillna, transformations={}, transformation_params={}
                    )
                    pd.testing.assert_frame_equal(
                        GeneralTransformer(**params).fit_transform(with_inf),
                        GeneralTransformer(**params).fit_transform(with_nan),
                    )

    def test_feature_detector_survives_inf(self):
        df = _weekly_wide_df(300)
        df.iloc[100, 0] = np.inf
        detector = TimeSeriesFeatureDetector().fit(df)
        self.assertTrue(np.isfinite(detector.components["s0"]["noise"]).all())


class TestForecastLengthAndMetrics(unittest.TestCase):
    def _fitted_prediction(self, forecast_length):
        model = ModelPrediction(
            forecast_length=forecast_length,
            transformation_dict={
                "fillna": "ffill",
                "transformations": {},
                "transformation_params": {},
            },
            model_str="LastValueNaive",
            parameter_dict={},
            frequency="D",
        )
        return model.fit(_weekly_wide_df(60))

    def test_wrong_length_forecasts_raise(self):
        model = self._fitted_prediction(1)
        self.assertEqual(model.predict(1).forecast.shape[0], 1)
        # a longer horizon than constructed for is a legitimate request
        self.assertEqual(model.predict(5).forecast.shape[0], 5)
        for returned_length in (3, 7):
            with self.subTest(returned_length=returned_length):
                wrong = model.model.predict(returned_length)
                with mock.patch.object(model.model, "predict", return_value=wrong):
                    with self.assertRaisesRegex(ValueError, "improper forecast_length"):
                        model.predict(5)

    def test_mda_perfect_forecast_is_one(self):
        values = np.arange(5.0)[:, None]
        np.testing.assert_allclose(mda(values, values), [1.0])

    def test_series_mape_scaler_handles_zero_and_negative_means(self):
        df_train = pd.DataFrame(
            {"zero_mean": [-2.0, 2.0], "all_zero": [0.0, 0.0], "negative": [-4.0, -6.0]}
        )
        results = TemplateEvalObject(
            model_results=pd.DataFrame(
                {
                    "ID": ["m1"],
                    "Model": ["LastValueNaive"],
                    "ModelParameters": ["{}"],
                    "TransformationParameters": ["{}"],
                    "Ensemble": [0],
                    "Exceptions": [None],
                    "Runs": [1],
                    "smape": [1.0],
                    "TotalRuntime": [pd.Timedelta(seconds=1)],
                }
            ),
            per_series_mae=pd.DataFrame(
                [[1.0, 0.25, 1.0]], index=["m1"], columns=df_train.columns
            ),
        )
        row = validation_aggregation(results, df_train=df_train).model_results.iloc[0]
        self.assertAlmostEqual(row["lowest_series_mape"], 20.0)
        self.assertEqual(row["lowest_series_mape_name"], "negative")
        self.assertAlmostEqual(row["highest_series_mape"], 50.0)
        self.assertEqual(row["highest_series_mape_name"], "zero_mean")


class TestAnomalyDetectorEvalPeriod(unittest.TestCase):
    def test_prediction_interval_respects_eval_period(self):
        df = _weekly_wide_df(80)
        detector = AnomalyDetector(
            output="multivariate",
            method="prediction_interval",
            transform_dict=None,
            forecast_params={
                "model_name": "LastValueNaive",
                "model_param_dict": {},
                "model_transform_dict": {
                    "fillna": "ffill",
                    "transformations": {},
                    "transformation_params": {},
                },
            },
            method_params={"prediction_interval": 0.9},
            eval_period=20,
            n_jobs=1,
        )
        anomalies, _ = detector.detect(df)
        self.assertTrue(anomalies.index.equals(df.index[-20:]))


class TestFeatureDetectorGaps(unittest.TestCase):
    def test_long_gap_does_not_create_false_events(self):
        false_level_shifts = 0
        for seed in (0, 1):
            df = _weekly_wide_df(900, seed=seed)
            df.iloc[400:490] = np.nan
            detector = TimeSeriesFeatureDetector().fit(df)
            for col in df.columns:
                false_level_shifts += len(detector.level_shifts[col])
                with self.subTest(seed=seed, col=col):
                    self.assertEqual(detector.noise_changepoints[col], [])
                    self.assertEqual(detector.series_types[col], "standard")
        # gap-free noise also yields the odd false shift (about 1 in 18 series); the
        # forward fill gave several here, so allow one across the 6 series
        self.assertLessEqual(false_level_shifts, 1)

    def test_shift_inside_gap_is_still_found(self):
        df = _weekly_wide_df(900)
        df.iloc[600:] += 6
        df.iloc[585:600] = np.nan
        detector = TimeSeriesFeatureDetector().fit(df)
        for col in df.columns:
            offsets = [
                abs((pd.Timestamp(entry[0]) - df.index[600]).days)
                for entry in detector.level_shifts[col]
            ]
            self.assertTrue(offsets and min(offsets) <= 20, col)

    def test_short_gaps_and_empty_series_keep_existing_fill(self):
        index = pd.date_range("2024-01-01", periods=40)
        residual = pd.DataFrame({"short": 5.0, "empty": 0.0}, index=index)
        observed = pd.DataFrame(True, index=index, columns=residual.columns)
        observed.iloc[10:13, 0] = False
        residual.iloc[10:13, 0] = 9.0
        observed["empty"] = False
        filled = TimeSeriesFeatureDetector._steady_fill_long_gaps(residual, observed)
        pd.testing.assert_frame_equal(filled, residual)


class TestFeatureDetectorPeriodsAndOffsets(unittest.TestCase):
    def test_single_dominant_period_is_fitted(self):
        period = 23
        df = _weekly_wide_df(900, period=period)
        params = dict(TimeSeriesFeatureDetector().seasonality_params)
        params["datepart_method"] = "adaptive_fourier"
        detector = TimeSeriesFeatureDetector(seasonality_params=params).fit(df)
        truth = 6 * np.sin(2 * np.pi * np.arange(900) / period)
        fitted = np.asarray(detector.components["s0"]["seasonality"])
        self.assertGreater(1 - np.var(fitted - truth) / np.var(truth), 0.8)
        # forecast must rebuild the same single-period features
        self.assertEqual(detector.forecast(14).forecast.shape, (14, 3))

    def test_day_offset_keeps_hours(self):
        detector = TimeSeriesFeatureDetector()
        detector.date_index = pd.date_range("2024-01-01", periods=72, freq="h")
        whole = detector._date_to_day_offset("2024-01-03")
        self.assertIsInstance(whole, int)
        self.assertEqual(whole, 2)
        for hour in range(1, 24):
            date = pd.Timestamp("2024-01-02") + pd.Timedelta(hours=hour)
            offset = detector._date_to_day_offset(date)
            restored = detector.date_index[0] + pd.Timedelta(days=offset).round("s")
            self.assertEqual(restored, date)


_FFILL_ONLY = {"fillna": "ffill", "transformations": {}, "transformation_params": {}}


class TestFailuresAreNotHidden(unittest.TestCase):
    def test_failed_statsmodels_series_uses_last_value_not_zero(self):
        from autots.models import statsmodels as statsmodels_models
        import statsmodels.tsa.holtwinters as holtwinters

        df = _weekly_wide_df(80) + 1000
        cases = {
            "ETS": (
                holtwinters,
                "ExponentialSmoothing",
                {"trend": None, "seasonal": None, "damped_trend": False},
            ),
            "ARIMA": (
                statsmodels_models,
                "SARIMAX",
                {"p": 1, "d": 0, "q": 0, "regression_type": None},
            ),
        }
        for model_name, (module, attribute, params) in cases.items():
            original = getattr(module, attribute)

            def fail_on_one_series(series, *args, **kwargs):
                if series.name == "s1":
                    raise np.linalg.LinAlgError("forced")
                return original(series, *args, **kwargs)

            with (
                self.subTest(model=model_name),
                mock.patch.object(module, attribute, fail_on_one_series),
            ):
                result = model_forecast(
                    model_name, params, _FFILL_ONLY, df, 7, n_jobs=1
                )
                np.testing.assert_allclose(result.forecast["s1"], df["s1"].iloc[-1])
                self.assertTrue(
                    (result.lower_forecast["s1"] < result.upper_forecast["s1"]).all()
                )
                self.assertTrue((result.forecast[["s0", "s2"]] > 900).all(axis=None))

    def test_back_forecast_failed_split_is_nan(self):
        df = _weekly_wide_df(120)
        calls = []

        def fail_third_split(*args, **kwargs):
            calls.append(1)
            if len(calls) == 3:
                raise ValueError("forced")
            return model_forecast(*args, **kwargs)

        with mock.patch.object(auto_model, "model_forecast", fail_third_split):
            result = back_forecast(
                df, "LastValueNaive", {}, _FFILL_ONLY, n_splits=6, forecast_length=20
            )
        for frame in (
            result.forecast,
            result.upper_forecast,
            result.lower_forecast,
        ):
            self.assertTrue(frame.index.equals(df.index))
            self.assertTrue(frame.iloc[40:60].isna().all(axis=None))
            self.assertTrue(frame.drop(df.index[40:60]).notna().all(axis=None))

    def test_failed_backcast_split_does_not_break_or_flag_anomalies(self):
        df = _weekly_wide_df(120)
        for method in ("LOF", "OneClassSVM", "GaussianMixture", "zscore"):
            calls = []

            def fail_some_splits(*args, **kwargs):
                calls.append(1)
                if 10 < len(calls) <= 15:
                    raise ValueError("forced")
                return model_forecast(*args, **kwargs)

            detector = AnomalyDetector(
                output="multivariate",
                method=method,
                transform_dict=None,
                forecast_params={
                    "model_name": "LastValueNaive",
                    "model_param_dict": {},
                    "model_transform_dict": _FFILL_ONLY,
                },
                method_params={},
                n_jobs=1,
            )
            with (
                self.subTest(method=method),
                mock.patch.object(auto_model, "model_forecast", fail_some_splits),
            ):
                anomalies, _ = detector.detect(df)
                self.assertEqual(anomalies.shape, df.shape)
                # no forecast means no evidence, so failed rows are not flagged
                no_forecast = detector.df_anomaly.isna()
                self.assertTrue(no_forecast.any(axis=None))
                self.assertFalse((anomalies[no_forecast] == -1).any(axis=None))

    def test_future_regressor_warns_on_missing_dates(self):
        df = _weekly_wide_df(120)
        regressor = pd.DataFrame({"x": 5.0}, index=df.index)
        cases = {
            "short": (regressor.iloc[:-20], 20),
            "same length, wrong dates": (regressor.shift(20, freq="D"), 20),
            "longer but complete": (
                pd.DataFrame({"x": 5.0}, index=pd.date_range(df.index[0], periods=134)),
                0,
            ),
        }
        for name, (candidate, n_missing) in cases.items():
            with self.subTest(name):
                model = AutoTS(forecast_length=7, num_validations=1, verbose=-1)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit_data(df, future_regressor=candidate)
                messages = [
                    str(x.message) for x in caught if "future_regressor" in str(x)
                ]
                self.assertEqual(len(messages), int(n_missing > 0))
                if n_missing:
                    self.assertIn(f"missing {n_missing} of 120", messages[0])
                used = model.future_regressor_train
                self.assertTrue(used.index.equals(df.index))
                self.assertEqual(int((used["x"] == 0).sum()), n_missing)

    def test_under_and_overestimate_average_across_rounds(self):
        n_rounds = 3
        results = TemplateEvalObject(
            model_results=pd.DataFrame(
                {
                    "ID": "m1",
                    "Model": "LastValueNaive",
                    "ModelParameters": "{}",
                    "TransformationParameters": "{}",
                    "Ensemble": 0,
                    "Exceptions": None,
                    "Runs": 1,
                    "underestimate": [-1.0, -2.0, -3.0],
                    "overestimate": [2.0, 4.0, 6.0],
                    "TotalRuntime": pd.Timedelta(seconds=1),
                },
                index=range(n_rounds),
            )
        )
        row = validation_aggregation(results).model_results.iloc[0]
        self.assertEqual(row["Runs"], n_rounds)
        self.assertAlmostEqual(row["underestimate"], -2.0)
        self.assertAlmostEqual(row["overestimate"], 4.0)


class TestSklearnAnomalyMethodsWithMissingData(unittest.TestCase):
    methods = ("LOF", "OneClassSVM", "GaussianMixture")

    def test_gap_result_matches_the_observed_rows_alone(self):
        df = _weekly_wide_df(300)
        df.iloc[200, 0] += 60
        df.iloc[50:110, 0] = np.nan
        observed = df["s0"].notna()
        for method in self.methods:
            with self.subTest(method=method):
                flags, scores = detect_anomalies(df, "multivariate", method)
                alone, alone_scores = detect_anomalies(
                    df.loc[observed, ["s0"]], "multivariate", method
                )
                self.assertEqual(flags["s0"].iloc[200], -1)
                self.assertTrue((flags.loc[~observed, "s0"] == 1).all())
                self.assertTrue(scores.loc[~observed, "s0"].isna().all())
                pd.testing.assert_series_equal(flags.loc[observed, "s0"], alone["s0"])
                pd.testing.assert_series_equal(
                    scores.loc[observed, "s0"], alone_scores["s0"]
                )

    def test_empty_series_do_not_fail_or_change_the_others(self):
        df = _weekly_wide_df(200)
        with_empty = df.assign(empty=np.nan, single=np.nan)
        with_empty.iloc[5, -1] = 1.0
        for method in self.methods:
            with self.subTest(method=method):
                expected, _ = detect_anomalies(df, "multivariate", method)
                flags, _ = detect_anomalies(with_empty, "multivariate", method)
                pd.testing.assert_frame_equal(flags[df.columns], expected)
                self.assertTrue((flags[["empty", "single"]] == 1).all(axis=None))

    def test_univariate_only_skips_fully_missing_rows(self):
        df = _weekly_wide_df(200).assign(empty=np.nan)
        df.iloc[20:30] = np.nan
        df.iloc[60:70, 0] = np.nan
        for method in self.methods:
            with self.subTest(method=method):
                flags, scores = detect_anomalies(df, "univariate", method)
                self.assertEqual(flags.shape, (200, 1))
                self.assertTrue((flags.iloc[20:30] == 1).all(axis=None))
                missing = scores.iloc[:, 0].isna()
                self.assertEqual(df.index[missing].tolist(), df.index[20:30].tolist())

    def test_feature_detector_with_lof_and_gaps(self):
        df = _weekly_wide_df(400)
        df.iloc[300, 1] += 60
        df.iloc[100:115, 0] = np.nan
        df.iloc[200, 1] = np.nan
        for mode in ("multivariate", "univariate"):
            with self.subTest(mode=mode):
                detector = TimeSeriesFeatureDetector(
                    detection_mode=mode,
                    anomaly_params={
                        "method": "LOF",
                        "method_params": {},
                        "fillna": "ffill",
                        "transform_dict": None,
                    },
                ).fit(df)
                dates = {record[0] for record in detector.anomalies["s1"]}
                self.assertIn(df.index[300], dates)


class TestInverseMeanWeights(unittest.TestCase):
    def test_weights_are_finite_and_follow_scale(self):
        df = pd.DataFrame(
            {
                "small": [1.0, 3.0, 2.0, np.nan],
                "large": [100.0, 300.0, 200.0, 200.0],
                "negative": [-4.0, -4.0, -4.0, -4.0],
                "cancels": [-10.0, 10.0, -10.0, 10.0],
                "zeros": 0.0,
                "empty": np.nan,
            }
        )
        weights = inverse_mean_weights(df)
        expected = {"small": 0.5, "large": 0.005, "negative": 0.25, "cancels": 0.1}
        for name, value in expected.items():
            self.assertAlmostEqual(weights[name], value)
        self.assertAlmostEqual(weights["zeros"], np.median(list(expected.values())))
        self.assertTrue(np.isnan(weights["empty"]))
        self.assertEqual(inverse_mean_weights(df[["zeros"]]).tolist(), [1.0])

    def test_fit_completes_with_zero_mean_series(self):
        df = _weekly_wide_df(120)
        df["centered"] = df["s0"] - df["s0"].mean()
        df["zeros"] = 0.0
        for subset in (None, 3):
            with self.subTest(subset=subset):
                model = AutoTS(
                    forecast_length=7,
                    max_generations=1,
                    num_validations=1,
                    model_list=["LastValueNaive", "AverageValueNaive"],
                    transformer_list="superfast",
                    ensemble=None,
                    subset=subset,
                    verbose=-1,
                    n_jobs=1,
                ).fit(df, weights="inverse_mean")
                self.assertTrue(np.isfinite(list(model.weights.values())).all())
                results = model.initial_results.model_results
                scored = results.loc[results["Exceptions"].isna(), "smape_weighted"]
                self.assertTrue(np.isfinite(scored.astype(float)).all())


if __name__ == "__main__":
    unittest.main()
