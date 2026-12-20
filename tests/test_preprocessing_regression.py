"""PreprocessingRegression: stage alignment, train/predict feature parity, memory cap."""

import json
import unittest

import numpy as np
import pandas as pd

from autots.models.preprocessing_regression import PreprocessingRegression
from autots.models.sklearn import WindowRegression

TREE = {"model": "DecisionTree", "model_params": {}}
LINEAR = {"model": "ElasticNet", "model_params": {"alpha": 1e-6, "l1_ratio": 0.5}}


def seasonal_panel(rows=200, series=3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(rows)
    data = {
        f"s{i}": 100 * (i + 1)
        + 0.5 * t
        + 10 * np.sin(2 * np.pi * t / 7 + i)
        + rng.normal(0, 1, rows)
        for i in range(series)
    }
    return pd.DataFrame(data, index=pd.date_range("2020-01-01", periods=rows, freq="D"))


def chain(*names, params=None):
    params = params or {}
    return {
        "fillna": "ffill",
        "transformations": {i: name for i, name in enumerate(names)},
        "transformation_params": {i: params.get(i, {}) for i in range(len(names))},
    }


def make_model(transformation_dict, **kwargs):
    settings = dict(
        forecast_length=7,
        window_size=10,
        one_step=False,
        processed_y=True,
        datepart_method=None,
        regression_model=TREE,
        n_jobs=1,
    )
    settings.update(kwargs)
    return PreprocessingRegression(transformation_dict=transformation_dict, **settings)


class TestStageAlignment(unittest.TestCase):
    def test_expanding_stages_fit_and_contribute_no_features(self):
        cases = {
            "ThetaTransformer": {},
            "ReconciliationTransformer": {},
            "RollingMeanTransformer": {"window": 7, "macro_micro": True},
        }
        df = seasonal_panel()
        for name, params in cases.items():
            for one_step in (False, True):
                with self.subTest(transformer=name, one_step=one_step):
                    model = make_model(
                        chain("StandardScaler", name, "MinMaxScaler", params={1: params}),
                        one_step=one_step,
                    ).fit(df)
                    self.assertEqual(model.aligned_keys, [0])
                    # raw + scaler stage only; direct mode adds the step column
                    expected = 2 * model.window_size + (0 if one_step else 1)
                    self.assertEqual(model.X.shape[1], expected)
                    forecast = model.predict(just_point_forecast=True)
                    self.assertEqual(forecast.shape, (7, df.shape[1]))
                    self.assertTrue(np.isfinite(forecast.to_numpy()).all())

    def test_processed_target_is_last_aligned_stage_in_raw_scale(self):
        df = seasonal_panel() * 1000
        model = make_model(chain("StandardScaler", "ThetaTransformer")).fit(df)
        self.assertEqual(model.target_stage_key, 0)
        # standardized targets, raw-scale forecast
        self.assertLess(np.abs(model.Y).max(), 10)
        forecast = model.predict(just_point_forecast=True)
        ratio = forecast.mean() / df.tail(14).mean()
        self.assertTrue(((ratio > 0.8) & (ratio < 1.2)).all(), ratio)

    def test_shape_preserving_expanding_stage_stays_a_feature_not_target(self):
        # RollingMeanTransformer is listed as expanding but keeps the data's shape:
        # it and later stages are features, while the target stops before it
        df = seasonal_panel() * 1000
        model = make_model(
            chain(
                "StandardScaler",
                "RollingMeanTransformer",
                "DifferencedTransformer",
                params={1: {"window": 7, "fixed": True}},
            )
        ).fit(df)
        self.assertEqual(model.aligned_keys, [0, 1, 2])
        self.assertEqual(model.target_stage_key, 0)
        self.assertEqual(model.X.shape[1], 4 * model.window_size + 1)
        self.assertLess(np.abs(model.Y).max(), 10)
        forecast = model.predict(just_point_forecast=True)
        ratio = forecast.mean() / df.tail(14).mean()
        self.assertTrue(((ratio > 0.8) & (ratio < 1.2)).all(), ratio)

    def test_slice_trims_history_and_inverts_cleanly(self):
        df = seasonal_panel()
        for one_step in (False, True):
            with self.subTest(one_step=one_step):
                model = make_model(
                    chain("Slice", "DifferencedTransformer", params={0: {"method": 0.5}}),
                    one_step=one_step,
                ).fit(df)
                self.assertEqual(len(model.history_df), 100)
                self.assertEqual(model.aligned_keys, [1])
                forecast = model.predict(just_point_forecast=True)
                self.assertTrue(np.isfinite(forecast.to_numpy()).all())


class TestPredictFeatureParity(unittest.TestCase):
    def test_direct_predict_window_matches_training_features(self):
        df = seasonal_panel()
        model = make_model(chain("DifferencedTransformer", "MinMaxScaler")).fit(df)
        w = model.window_size
        expected_raw = df.to_numpy()[-w:].T
        expected_diff = np.diff(df.to_numpy(), axis=0)[-w:].T
        np.testing.assert_allclose(model.last_feature_window[:, :w], expected_raw)
        np.testing.assert_allclose(model.last_feature_window[:, w : 2 * w], expected_diff)
        # update path rebuilds from the full history, not a window_size stub
        stored = model.last_feature_window.copy()
        before = model.predict(just_point_forecast=True)
        after = model.predict(df=df, just_point_forecast=True)
        np.testing.assert_allclose(model.last_feature_window, stored)
        np.testing.assert_allclose(after.to_numpy(), before.to_numpy())

    def test_one_step_processed_difference_extends_trend(self):
        t = np.arange(120, dtype=float)
        df = pd.DataFrame(
            {"a": 5 + 2 * t, "b": 50 + 0.5 * t},
            index=pd.date_range("2021-01-01", periods=120, freq="D"),
        )
        model = make_model(
            chain("DifferencedTransformer"), one_step=True, regression_model=LINEAR
        ).fit(df)
        forecast = model.predict(just_point_forecast=True)
        steps = np.arange(1, 8)[:, None]
        expected = df.iloc[-1].to_numpy() + steps * np.array([2.0, 0.5])
        np.testing.assert_allclose(forecast.to_numpy(), expected, rtol=1e-3)

    def test_one_step_fourier_dateparts_keep_training_width(self):
        df = seasonal_panel(rows=150)
        model = make_model(
            chain("SeasonalDifference", params={0: {"lag_1": 7, "method": "LastValue"}}),
            one_step=True,
            processed_y=False,
            datepart_method="common_fourier",
        ).fit(df)
        forecast = model.predict(just_point_forecast=True)
        self.assertTrue(np.isfinite(forecast.to_numpy()).all())


class TestTrainingRowCap(unittest.TestCase):
    def test_cap_limits_rows_and_keeps_latest_origin(self):
        df = seasonal_panel()
        model = make_model(chain("StandardScaler"), max_windows=50).fit(df)
        self.assertEqual(model.X.shape[0], 50)
        w = model.window_size
        latest = df.to_numpy()[-w - 1 : -1].T  # window ending one row before the end
        for series in range(df.shape[1]):
            match = np.isclose(model.X[:, :w], latest[series]).all(axis=1)
            self.assertTrue((match & (model.X[:, -1] == 1)).any())

    def test_uncapped_rows_keep_step_major_order(self):
        df = seasonal_panel(rows=40, series=2)
        model = make_model(chain("StandardScaler"), processed_y=False).fit(df)
        n_windows = 40 - model.window_size + 1
        counts = [(n_windows - s) * 2 for s in range(1, 8)]
        np.testing.assert_array_equal(model.X[:, -1], np.repeat(np.arange(1, 8), counts))
        # last rows target the final observation of each series
        np.testing.assert_allclose(model.Y[-2:], df.iloc[-1].to_numpy())


class TestCompatibility(unittest.TestCase):
    def test_old_import_path(self):
        from autots.models.sklearn import PreprocessingRegression as OldPath

        self.assertIs(OldPath, PreprocessingRegression)

    def test_new_params_round_trip(self):
        df = seasonal_panel(rows=120, series=2)
        params = PreprocessingRegression().get_new_params(method="fast")
        self.assertIn("max_windows", params)
        params.update(transformation_dict=chain("StandardScaler"), regression_type=None)
        model = PreprocessingRegression(forecast_length=5, n_jobs=1, **params).fit(df)
        self.assertEqual(model.get_params()["max_windows"], params["max_windows"])

    def test_templates_66_and_67_run(self):
        try:
            import lightgbm  # noqa: F401
        except Exception:
            self.skipTest("lightgbm not installed")
        from autots import load_daily
        from autots.evaluator.auto_model import ModelPrediction
        from autots.templates.general import general_template

        df = load_daily(long=False).iloc[-400:, :3].ffill().bfill()
        regressor = pd.DataFrame(
            {"r": np.arange(len(df) + 14, dtype=float)},
            index=pd.date_range(df.index[0], periods=len(df) + 14, freq="D"),
        )
        for template_id in ("66", "67"):
            with self.subTest(template=template_id):
                row = general_template.loc[template_id]
                params = json.loads(row["ModelParameters"])
                model = ModelPrediction(
                    forecast_length=14,
                    transformation_dict=json.loads(row["TransformationParameters"]),
                    model_str="PreprocessingRegression",
                    parameter_dict=params,
                    n_jobs=1,
                )
                model.fit(df, future_regressor=regressor.reindex(df.index))
                forecast = model.predict(
                    14, future_regressor=regressor.iloc[-14:]
                ).forecast
                self.assertTrue(np.isfinite(forecast.to_numpy()).all())


class TestDatepartWidthStability(unittest.TestCase):
    def test_holiday_columns_do_not_depend_on_index(self):
        try:
            import holidays  # noqa: F401
        except Exception:
            self.skipTest("holidays not installed")
        from autots.tools.holiday import holiday_flag

        # pre-1954 US Veterans Day is named Armistice Day
        history = pd.date_range("1950-01-01", "2018-12-01", freq="MS")
        future = pd.date_range("2019-01-01", periods=12, freq="MS")
        hist_cols = holiday_flag(history, country="US", encode_holiday_type=True).columns
        fut_cols = holiday_flag(future, country="US", encode_holiday_type=True).columns
        self.assertListEqual(list(hist_cols), list(fut_cols))

    def test_holiday_columns_stable_outside_package_coverage(self):
        try:
            import holidays  # noqa: F401
        except Exception:
            self.skipTest("holidays not installed")
        from autots.tools.holiday import holiday_flag

        # some countries have no holidays defined for later years
        history = pd.date_range("2018-01-01", "2025-12-31", freq="D")
        future = pd.date_range("2030-01-01", "2031-12-31", freq="D")
        hist = holiday_flag(history, country="UA", encode_holiday_type=True)
        fut = holiday_flag(future, country="UA", encode_holiday_type=True)
        self.assertListEqual(list(hist.columns), list(fut.columns))
        self.assertEqual(fut.to_numpy().sum(), 0)

    def test_one_row_forecast_keeps_fourier_dateparts(self):
        index = pd.date_range("2024-01-01", periods=500, freq="h")
        df = pd.DataFrame(
            np.random.default_rng(0).normal(size=(500, 2)).cumsum(axis=0),
            index=index,
            columns=["a", "b"],
        )
        for one_step in (False, True):
            with self.subTest(one_step=one_step):
                model = make_model(
                    chain("StandardScaler"),
                    forecast_length=1,
                    one_step=one_step,
                    datepart_method="common_fourier",
                ).fit(df)
                n_window = 2 * model.window_size + (0 if one_step else 1)
                extras = model._construct_extras(model.create_forecast_index(1), None)
                self.assertEqual(extras.shape[1], model.X.shape[1] - n_window)
                self.assertTrue(np.isfinite(extras).all())

    def test_window_regression_monthly_datepart(self):
        rng = np.random.default_rng(1)
        index = pd.date_range("1950-01-01", periods=300, freq="MS")
        df = pd.DataFrame(
            rng.normal(size=(300, 2)).cumsum(axis=0), index=index, columns=["a", "b"]
        )
        for method in ("simple", "common_fourier"):
            with self.subTest(datepart_method=method):
                model = WindowRegression(
                    window_size=10,
                    forecast_length=12,
                    datepart_method=method,
                    regression_model=TREE,
                    n_jobs=1,
                ).fit(df)
                forecast = model.predict(12, just_point_forecast=True)
                self.assertTrue(np.isfinite(forecast.to_numpy()).all())


if __name__ == "__main__":
    unittest.main()
