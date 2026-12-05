"""Tests for pretrained foundation model wrappers (Chronos, Timestral).

The first group needs no optional dependency: it exercises the shared base with
a fake backend. Real-backend smoke tests skip unless the package is installed.
"""

import importlib.util
import time
import unittest
import warnings

import numpy as np
import pandas as pd

from autots import load_daily
from autots.models import foundation_base
from autots.models.foundation_base import (
    FoundationModelBase,
    build_known_covariates,
    interpolate_quantile_level,
    quantiles_to_prediction_interval,
    wide_to_context_array,
)

HAS_CHRONOS = importlib.util.find_spec("chronos") is not None
HAS_TIMESTRAL = importlib.util.find_spec("timestral") is not None


class FakeFoundationModel(FoundationModelBase):
    """Backend returning quantiles = last value + level offset; records calls."""

    levels = [0.05, 0.25, 0.5, 0.75, 0.95]
    load_count = 0

    def _load_backend(self, repo_id, device):
        FakeFoundationModel.load_count += 1
        return {"repo_id": repo_id, "device": device}

    def _infer_quantiles(self, pipeline, context, prediction_length, known_covariates):
        self.last_context_shape = context.shape
        self.last_covariates = known_covariates
        last_value = np.nan_to_num(context[..., -1:], nan=0.0)  # (B, V, 1)
        offsets = np.asarray(self.levels) - 0.5
        quantiles = last_value[..., None] + offsets  # (B, V, 1, Q)
        quantiles = np.repeat(quantiles, prediction_length, axis=2)
        return self.levels, quantiles


def synthetic_wide(n_rows=60, n_series=4):
    index = pd.date_range("2024-01-01", periods=n_rows, freq="D")
    values = np.arange(n_rows)[:, None] + 10.0 * np.arange(n_series)[None, :]
    return pd.DataFrame(values.astype(float), index=index, columns=[f"s{i}" for i in range(n_series)])


class QuantileConversionTest(unittest.TestCase):
    def test_exact_levels_at_central_interval(self):
        levels = [0.05, 0.5, 0.95]
        q = np.array([[[1.0, 2.0, 3.0]]])
        point, lower, upper = quantiles_to_prediction_interval(levels, q, 0.9)
        self.assertEqual(point.item(), 2.0)
        self.assertEqual(lower.item(), 1.0)
        self.assertEqual(upper.item(), 3.0)

    def test_interpolation_and_monotone_width(self):
        levels = [0.1, 0.5, 0.9]
        q = np.array([0.0, 5.0, 10.0])
        self.assertAlmostEqual(interpolate_quantile_level(levels, q, 0.3), 2.5)
        widths = []
        for pi in [0.2, 0.5, 0.8]:
            _, lower, upper = quantiles_to_prediction_interval(levels, q, pi)
            self.assertLessEqual(lower, upper)
            widths.append(upper - lower)
        self.assertTrue(np.all(np.diff(widths) > 0))

    def test_clipped_beyond_available_levels(self):
        levels = [0.1, 0.5, 0.9]
        q = np.array([0.0, 5.0, 10.0])
        _, lower, upper = quantiles_to_prediction_interval(levels, q, 0.99)
        self.assertEqual(lower, 0.0)
        self.assertEqual(upper, 10.0)

    def test_crossed_quantiles_are_sorted(self):
        _, lower, upper = quantiles_to_prediction_interval([0.1, 0.5, 0.9], np.array([9.0, 5.0, 1.0]), 0.8)
        self.assertLessEqual(lower, upper)


class ShapingTest(unittest.TestCase):
    def test_context_shapes_and_nan_passthrough(self):
        values = np.arange(12, dtype=float).reshape(4, 3)  # (T=4, n_series=3)
        values[0, 1] = np.nan
        independent = wide_to_context_array(values)
        joint = wide_to_context_array(values, joint_series=True)
        self.assertEqual(independent.shape, (3, 1, 4))
        self.assertEqual(joint.shape, (1, 3, 4))
        self.assertTrue(np.isnan(independent[1, 0, 0]))
        np.testing.assert_array_equal(independent[:, 0, :], joint[0])

    def test_known_covariates(self):
        train = np.array([[1.0, 10.0], [np.nan, 11.0], [3.0, 12.0]])
        future = np.array([[4.0, 13.0], [5.0, 14.0]])
        cov = build_known_covariates(train, future)
        self.assertEqual(cov.shape, (2, 5))
        np.testing.assert_allclose(cov[0], [1.0, 1.0, 3.0, 4.0, 5.0])


class FakeBackendEndToEndTest(unittest.TestCase):
    def setUp(self):
        foundation_base.clear_pipeline_cache()
        FakeFoundationModel.load_count = 0

    def test_fit_predict_prediction_object(self):
        df = synthetic_wide()
        model = FakeFoundationModel(forecast_length=5, context_length=20, prediction_interval=0.9, batch_size=3)
        prediction = model.fit(df).predict()
        self.assertEqual(prediction.forecast.shape, (5, 4))
        self.assertEqual(list(prediction.forecast.columns), list(df.columns))
        self.assertEqual(prediction.forecast.index[0], df.index[-1] + pd.Timedelta(days=1))
        np.testing.assert_allclose(prediction.forecast.iloc[0].to_numpy(), df.iloc[-1].to_numpy())
        np.testing.assert_allclose((prediction.upper_forecast - prediction.forecast).to_numpy(), 0.45)
        self.assertTrue((prediction.lower_forecast <= prediction.forecast).all().all())
        # batch_size=3 over 4 series -> context trimmed to 20 rows, last batch has 1 series
        self.assertEqual(model.last_context_shape, (1, 1, 20))

    def test_joint_mode_shape(self):
        model = FakeFoundationModel(forecast_length=3, joint_series=True)
        prediction = model.fit(synthetic_wide()).predict()
        self.assertEqual(model.last_context_shape[:2], (1, 4))
        self.assertEqual(prediction.forecast.shape, (3, 4))

    def test_all_nan_column_isolated(self):
        df = synthetic_wide()
        df["s2"] = np.nan
        model = FakeFoundationModel(forecast_length=4)
        forecast = model.fit(df).predict(just_point_forecast=True)
        self.assertTrue(forecast["s2"].isna().all())
        self.assertTrue(forecast.drop(columns="s2").notna().all().all())
        self.assertEqual(model.last_context_shape[0], 3)

    def test_regressor_required_and_broadcast(self):
        df = synthetic_wide()
        regr = pd.DataFrame({"r": np.arange(len(df), dtype=float)}, index=df.index)
        with self.assertRaises(ValueError):
            FakeFoundationModel(forecast_length=4, regression_type="User").fit(df)
        model = FakeFoundationModel(forecast_length=4, regression_type="User", context_length=30)
        model.fit(df, future_regressor=regr)
        future = pd.DataFrame({"r": [100.0, 101.0, 102.0, 103.0]})
        model.predict(future_regressor=future)
        self.assertEqual(model.last_covariates.shape, (4, 1, 34))
        np.testing.assert_allclose(model.last_covariates[0, 0, -4:], future["r"].to_numpy())

    def test_pipeline_cache_reused_across_fits(self):
        df = synthetic_wide()
        for _ in range(3):
            FakeFoundationModel(forecast_length=2, checkpoint="x").fit(df).predict()
        self.assertEqual(FakeFoundationModel.load_count, 1)

    def test_pipeline_cache_evicts_by_bytes(self):
        original_budget = foundation_base.PIPELINE_CACHE_MAX_BYTES
        original_sizer = foundation_base._pipeline_weight_bytes
        try:
            foundation_base.PIPELINE_CACHE_MAX_BYTES = 250
            foundation_base._pipeline_weight_bytes = lambda pipeline: pipeline
            for key in ["a", "b", "c"]:
                foundation_base.get_cached_pipeline(key, lambda: 100)
            self.assertEqual(list(foundation_base._PIPELINE_CACHE), ["b", "c"])
            # an oversized newest entry is still kept, alone
            foundation_base.get_cached_pipeline("big", lambda: 1000)
            self.assertEqual(list(foundation_base._PIPELINE_CACHE), ["big"])
        finally:
            foundation_base.PIPELINE_CACHE_MAX_BYTES = original_budget
            foundation_base._pipeline_weight_bytes = original_sizer
            foundation_base.clear_pipeline_cache()

    def test_get_new_params_without_backends(self):
        from autots.evaluator.auto_model import ModelMonster

        for name in ["Chronos", "Timestral"]:
            for method in ["fast", "superfast", "deep", "random", "regressor"]:
                params = ModelMonster(name).get_new_params(method=method)
                model = ModelMonster(name, parameters=params)
                self.assertEqual(set(params), set(model.get_params()))
                if method == "regressor":
                    self.assertEqual(params["regression_type"], "User")

    def test_non_deep_search_skips_slow_tail(self):
        from autots.evaluator.auto_model import ModelMonster

        slow_checkpoints = {"chronos-3-small", "Timestral-209M"}
        for name in ["Chronos", "Timestral"]:
            for method in ["fast", "superfast", "random", "default"]:
                for _ in range(200):
                    params = ModelMonster(name).get_new_params(method=method)
                    self.assertNotIn(params["checkpoint"], slow_checkpoints)
                    self.assertLessEqual(params["context_length"], 2048)


def _real_backend_checks(test_case, model_name, checkpoint):
    from autots.evaluator.auto_model import ModelMonster

    df = load_daily(long=False).iloc[-400:]
    df = df.dropna(axis=1, how="all")
    df["all_nan"] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ModelMonster(
            model_name,
            parameters={"checkpoint": checkpoint, "context_length": 512},
            forecast_length=14,
        )
        prediction = model.fit(df).predict()
        forecast = prediction.forecast
        test_case.assertTrue(forecast["all_nan"].isna().all())
        valid = forecast.drop(columns="all_nan")
        test_case.assertTrue(np.isfinite(valid.to_numpy()).all())
        tol = 1e-6
        test_case.assertTrue((prediction.lower_forecast.drop(columns="all_nan") <= valid + tol).all().all())
        test_case.assertTrue((prediction.upper_forecast.drop(columns="all_nan") >= valid - tol).all().all())

        # cached weights: a refit on a new window must not reload
        start = time.time()
        ModelMonster(model_name, parameters={"checkpoint": checkpoint, "context_length": 512}, forecast_length=14).fit(
            df.iloc[:-14]
        ).predict()
        test_case.assertLess(time.time() - start, 30)

        # horizon past one decode pass (1024)
        long_fc = ModelMonster(
            model_name, parameters={"checkpoint": checkpoint, "context_length": 512}, forecast_length=1100
        ).fit(df.iloc[:, :2]).predict(just_point_forecast=True)
        test_case.assertEqual(long_fc.shape, (1100, 2))
        test_case.assertTrue(np.isfinite(long_fc.to_numpy()).all())

        # known-future regressor
        regr = pd.DataFrame({"dow": df.index.dayofweek.astype(float)}, index=df.index)
        future_index = pd.date_range(df.index[-1], periods=15, freq="D")[1:]
        future_regr = pd.DataFrame({"dow": future_index.dayofweek.astype(float)}, index=future_index)
        regr_model = ModelMonster(
            model_name,
            parameters={"checkpoint": checkpoint, "context_length": 512, "regression_type": "User"},
            forecast_length=14,
        )
        regr_fc = regr_model.fit(df.iloc[:, :3], future_regressor=regr).predict(
            future_regressor=future_regr, just_point_forecast=True
        )
        test_case.assertTrue(np.isfinite(regr_fc.to_numpy()).all())


@unittest.skipUnless(HAS_CHRONOS, "chronos-forecasting not installed")
class ChronosSmokeTest(unittest.TestCase):
    def test_chronos_2_small(self):
        _real_backend_checks(self, "Chronos", "chronos-2-small")

    def test_chronos_3_tiny(self):
        _real_backend_checks(self, "Chronos", "chronos-3-tiny")


@unittest.skipUnless(HAS_TIMESTRAL, "timestral not installed")
class TimestralSmokeTest(unittest.TestCase):
    def test_timestral_5m(self):
        _real_backend_checks(self, "Timestral", "Timestral-5M")


if __name__ == "__main__":
    unittest.main()
