# -*- coding: utf-8 -*-
"""Test metrics."""
import unittest
import numpy as np
import pandas as pd
from autots.models.base import PredictionObject
from autots.evaluator.feature_detector.loss.metrics import LossMetricsMixin
from autots.evaluator.metrics import containment


class TestMetrics(unittest.TestCase):
    def test_spectral_and_profile_metrics(self):
        """Test the new phase-invariant spectral and profile metrics."""
        np.random.seed(42)
        n = 365 * 2
        t = np.arange(n)
        
        # Create synthetic daily seasonality: weekly + yearly
        true_seasonality = 0.8 * np.sin(2 * np.pi * t / 7.0) + 1.2 * np.sin(2 * np.pi * t / 365.25)
        
        # 1. Good shape but slightly phase-shifted and amplitude scaled
        detected_good = 0.75 * np.sin(2 * np.pi * t / 7.0 + 0.3) + 1.1 * np.sin(2 * np.pi * t / 365.25 + 0.1)
        
        # 2. Bad shape (random noise)
        detected_bad = np.random.normal(0, np.std(true_seasonality), n)
        
        # 3. Flat (zero)
        detected_zero = np.zeros(n)
        
        # Test Spectral Penalty
        sp_good = LossMetricsMixin._component_spectral_penalty(detected_good, true_seasonality)
        sp_bad = LossMetricsMixin._component_spectral_penalty(detected_bad, true_seasonality)
        sp_zero = LossMetricsMixin._component_spectral_penalty(detected_zero, true_seasonality)
        
        self.assertLess(sp_good, 0.2, "Good shape should have low spectral penalty")
        self.assertGreater(sp_bad, sp_good, "Random noise should have higher spectral penalty than good shape")
        self.assertGreater(sp_zero, sp_good, "Zero signal should have higher spectral penalty than good shape")
        
        # Test Profile Correlation
        date_index = pd.date_range('2020-01-01', periods=n, freq='D')
        pc_good = LossMetricsMixin._component_profile_correlation(detected_good, true_seasonality, date_index)
        pc_bad = LossMetricsMixin._component_profile_correlation(detected_bad, true_seasonality, date_index)
        
        self.assertLess(pc_good, 0.1, "Good shape should have low profile penalty")
        self.assertGreater(pc_bad, pc_good, "Random noise should have higher profile penalty")
        
        # Test positional fallback (no date index)
        pc_no_idx = LossMetricsMixin._component_profile_correlation(detected_good, true_seasonality)
        self.assertLess(pc_no_idx, 0.2, "Positional profile matching should work without date index")

    def test_metrics(self):
        """This at least assures no changes in behavior go unnoticed, hopefully."""

        def custom_metric(A, F, df_train=None, prediction_interval=None):
            submission = F
            objective = A
            abs_err = np.nansum(np.abs(submission - objective))
            err = np.nansum((submission - objective))
            score = abs_err + abs(err)
            epsilon = 1
            big_sum = (
                np.nan_to_num(objective, nan=0.0, posinf=0.0, neginf=0.0).sum().sum()
                + epsilon
            )
            score /= big_sum
            return score

        predictions = PredictionObject()
        predictions.forecast = pd.DataFrame(
            {
                'a': [-10, 10, 10, -10, 0],  # perfect forecast
                'b': [0, 0, 0, 10, 10],
                'c': [np.nan, np.nan, np.nan, np.nan, np.nan],  # all NaN
            }
        )
        predictions.upper_forecast = pd.DataFrame(
            {
                'a': [10, 20, -10, 10, 20],
                'b': [0, 0, 0, 10, 10],
                'c': [0, np.nan, np.nan, np.nan, np.nan],
            }
        )
        predictions.lower_forecast = pd.DataFrame(
            {
                'a': [-10, 0, 10, 10, 0],
                'b': [-10, -10, -10, -10, -5],
                'c': [np.nan, np.nan, np.nan, np.nan, np.nan],
            }
        )
        actual = pd.DataFrame(
            {
                'a': [-10, 10, 10, -10, 0],
                'b': [0, 10, 0, 0, 10],
                'c': [np.nan, np.nan, np.nan, np.nan, np.nan],
            }
        )

        output_res = predictions.evaluate(
            actual,
            series_weights={'a': 10, 'b': 1, 'c': 1},
            df_train=actual,  # just used for SPL scaling
            per_timestamp_errors=False,
            custom_metric=custom_metric,
        )

        known_avg_metrics = pd.Series(
            [
                40.0,
                2.0,
                3.162,
                0.533,
                4.000,
                0,
                0,
                -5.0,
                1.240,
                5.0,
                1.240,
                0.513,  # spl, central pinball at q0.05/q0.95
                0.7,
                0.7,
                5.0,
                0.8,
                1.764,
                1.250,
                7.402,
                2.667,
                2.699,
                0.267,
                0.8,
                0.952,
            ],
            index=[
                'smape',
                'mae',
                'rmse',
                'made',
                'mage',
                'mate',
                'matse',
                'underestimate',
                'mle',
                'overestimate',
                'imle',
                'spl',
                'containment',
                'contour',
                'maxe',
                'oda',
                'dwae',
                'mqae',
                'ewmae',
                'uwmse',
                'smoothness',
                "wasserstein",
                "dwd",
                "custom",
            ],
        )
        # metrics are NaN (not 0) on the all-NaN series 'c', so averages cover only
        # a and b (weights 10 + 1, not all 12, which deflated them by 11/12)
        known_avg_metrics_weighted = pd.Series(
            [
                7.273,
                0.364,
                0.575,
                0.097,
                4.000,
                0,
                0,
                -0.909,
                0.225,
                0.909,
                0.225,
                0.643,  # spl
                0.618,
                0.782,
                0.909,
                0.964,
                1.139,
                0.227,
                1.346,
                0.485,
                3.156,
                0.048,
                0.145,
                0.952,
            ],
            index=[
                'smape',
                'mae',
                'rmse',
                'made',
                'mage',
                'mate',
                'matse',
                'underestimate',
                'mle',
                'overestimate',
                'imle',
                'spl',
                'containment',
                'contour',
                'maxe',
                'oda',
                'dwae',
                'mqae',
                'ewmae',
                'uwmse',
                'smoothness',
                "wasserstein",
                "dwd",
                "custom",
            ],
        )
        b_avg_metrics = pd.Series(
            [
                80.0,
                4.0,
                6.325,
                1.067,
                4.000,
                0,
                0,
                -10.0,
                2.480,
                10.0,
                2.480,
                0.353,  # spl
                0.8,
                0.6,
                10.0,
                0.60,
                2.527,
                2.50,
                14.803,
                5.333,
                2.140,
                0.533,
                1.600,
                0.952,
            ],
            index=[
                'smape',
                'mae',
                'rmse',
                'made',
                'mage',
                'mate',
                'matse',
                'underestimate',
                'mle',
                'overestimate',
                'imle',
                'spl',
                'containment',
                'contour',
                'maxe',
                'oda',
                'dwae',
                'mqae',
                'ewmae',
                'uwmse',
                'smoothness',
                "wasserstein",
                "dwd",
                "custom",
            ],
        )

        pred_avg_metrics = output_res.avg_metrics.round(3)
        pred_weighted_avg = output_res.avg_metrics_weighted.round(3)
        b_avg = output_res.per_series_metrics['b'].round(3)
        self.assertTrue((pred_avg_metrics == known_avg_metrics).all())
        self.assertTrue((pred_weighted_avg == known_avg_metrics_weighted).all())
        self.assertTrue((b_avg == b_avg_metrics).all())

        # No custom
        output_res = predictions.evaluate(
            actual,
            series_weights={'a': 10, 'b': 1, 'c': 1},
            df_train=actual,  # just used for SPL scaling
            per_timestamp_errors=False,
            custom_metric=None,
        )
        pred_avg_metrics = output_res.avg_metrics.round(3)
        self.assertEqual(pred_avg_metrics["custom"], 0.0)


class TestConstraint(unittest.TestCase):
    def test_constraints(self):
        """This at least assures no changes in behavior go unnoticed, hopefully."""
        predictions = PredictionObject()
        predictions.forecast = pd.DataFrame(
            {
                'a': [-10, 10, 10, -10, 0],  # perfect forecast
                'b': [0, 0, 0, 10, 10],
            }
        ).astype(float)
        df_train = predictions.forecast.copy() + 1
        predictions.upper_forecast = pd.DataFrame(
            {
                'a': [10, 20, -10, 10, 20],
                'b': [0, 0, 0, 10, 10],
            }
        ).astype(float)
        predictions.lower_forecast = pd.DataFrame(
            {
                'a': [-10, 0, 10, 10, 0],
                'b': [-10, -10, -10, -10, -5],
            }
        ).astype(float)
        predictions = predictions.apply_constraints(
            constraint_method="quantile",
            constraint_regularization=1,
            upper_constraint=None,
            lower_constraint=0.0,
            bounds=True,
            df_train=df_train,
        )
        predictions = predictions.apply_constraints(
            constraint_method="absolute",
            constraint_regularization=1,
            upper_constraint=[5.0, 5.0],
            lower_constraint=None,
            bounds=False,
            df_train=df_train,
        )
        self.assertTrue(10.0 == predictions.lower_forecast.max().max())
        predictions = predictions.apply_constraints(
            constraint_method="stdev",
            constraint_regularization=0.5,
            upper_constraint=0.5,
            lower_constraint=None,
            bounds=True,
            df_train=df_train,
        )
        # test lower constraint
        self.assertTrue((df_train.min() == predictions.lower_forecast.min()).all())
        self.assertTrue((df_train.min() == predictions.forecast.min()).all())
        self.assertTrue((df_train.min() == predictions.upper_forecast.min()).all())
        # test upper constraint
        self.assertTrue(10.0 == predictions.forecast.max().sum())
        self.assertTrue(
            (predictions.upper_forecast.round(2).max() == np.array([13.00, 8.87])).all()
        )


class FourArgumentMetric:
    """Old-style custom metric: never sees the interval bounds."""

    def __call__(self, A, F, df_train, prediction_interval):
        return np.nanmean(np.abs(A - F), axis=0)


class BoundsAwareMetric:
    """Picklable class metric that opts into the bounds by naming them."""

    def __call__(
        self, A, F, df_train, prediction_interval, upper_forecast=None, lower_forecast=None
    ):
        width = np.nanmean(np.asarray(upper_forecast) - np.asarray(lower_forecast), axis=0)
        return np.nanmean(np.abs(A - F), axis=0) + 0.0 * width


class TestCustomMetricBounds(unittest.TestCase):
    def _evaluate(self, custom_metric):
        from autots.evaluator.metrics import full_metric_evaluation

        rng = np.random.default_rng(0)
        actual = rng.normal(10, 1, (6, 3))
        forecast = actual + 0.5
        return full_metric_evaluation(
            actual,
            forecast,
            forecast + 1,
            forecast - 1,
            df_train=rng.normal(10, 1, (30, 3)),
            prediction_interval=0.8,
            custom_metric=custom_metric,
        )

    def test_four_argument_metric_still_runs(self):
        result = self._evaluate(FourArgumentMetric())
        np.testing.assert_allclose(result.loc["custom"].to_numpy(dtype=float), 0.5)

    def test_keyword_metric_gets_bounds_shaped_like_forecast(self):
        seen = {}

        def metric(A, F, df_train, prediction_interval, upper_forecast, lower_forecast):
            seen["upper"], seen["lower"] = upper_forecast, lower_forecast
            return np.nanmean(upper_forecast - lower_forecast, axis=0)

        result = self._evaluate(metric)
        self.assertEqual(seen["upper"].shape, (6, 3))
        self.assertEqual(seen["lower"].shape, (6, 3))
        np.testing.assert_allclose(result.loc["custom"].to_numpy(dtype=float), 2.0)

    def test_kwargs_metric_gets_bounds(self):
        def metric(A, F, df_train, prediction_interval, **kwargs):
            return np.nanmean(kwargs["upper_forecast"] - F, axis=0)

        result = self._evaluate(metric)
        np.testing.assert_allclose(result.loc["custom"].to_numpy(dtype=float), 1.0)

    def test_class_metric_through_superfast_autots_fit(self):
        from autots import AutoTS, load_daily

        df = load_daily(long=False).iloc[-200:, :3]
        model = AutoTS(
            forecast_length=7,
            model_list="superfast",
            max_generations=1,
            num_validations=1,
            ensemble=None,
            custom_metric=BoundsAwareMetric(),
            metric_weighting={"custom_weighting": 1, "smape_weighting": 0},
            n_jobs=1,
            verbose=0,
        ).fit(df)
        custom = model.results()["custom"]
        self.assertTrue(np.isfinite(custom).any())
        import pickle

        self.assertIsInstance(pickle.loads(pickle.dumps(BoundsAwareMetric())), BoundsAwareMetric)


class TestGenerateScoreZeroWeight(unittest.TestCase):
    """All-zero validation windows (solar at night) must not break the score."""

    weighting = {
        "custom_weighting": 5,
        "mae_weighting": 1,
        "spl_weighting": 3,
        "smape_weighting": 0,
        "rmse_weighting": 0,
        "runtime_weighting": 0.01,
    }

    def _results(self, smape_values):
        return pd.DataFrame(
            {
                "ID": ["seasonal_naive", "other"],
                "TotalRuntimeSeconds": [1.0, 30.0],
                "smape": smape_values,
                "smape_weighted": smape_values,
                "mae_weighted": [1.0, 1.2],
                "rmse_weighted": [1.0, 1.0],
                "custom_weighted": [1.0, 1.1],
                "spl_weighted": [0.5, 0.6],
            }
        )

    def test_zero_weight_smape_does_not_change_score(self):
        from autots.evaluator.auto_model import generate_score

        reference = generate_score(self._results([50.0, 60.0]), self.weighting, 0.8)
        for smape_values in ([0.0, 0.0], [1e-4, 2.0], [np.nan, np.nan]):
            score = generate_score(self._results(smape_values), self.weighting, 0.8)
            self.assertTrue(np.isfinite(score).all(), smape_values)
            np.testing.assert_allclose(score.to_numpy(), reference.to_numpy())
        self.assertLess(reference.iloc[0], reference.iloc[1])
        # near 10: custom 5 * 1 + mae 1 * 1 + spl 3 * 1 + small runtime
        self.assertLess(abs(reference.iloc[0] - 9.0), 0.1)

    def test_weighted_smape_still_used(self):
        from autots.evaluator.auto_model import generate_score

        weighting = dict(self.weighting, smape_weighting=1)
        low = generate_score(self._results([50.0, 60.0]), weighting, 0.8)
        high = generate_score(self._results([50.0, 100.0]), weighting, 0.8)
        self.assertGreater(high.iloc[1], low.iloc[1])


class NaNMetric:
    """Custom metric that cannot score this forecast (e.g. it diverged to 1e294)."""

    def __call__(self, actual, forecast, df_train, prediction_interval):
        return np.full(np.shape(actual)[1], np.nan)


class TestAllNaNMetricIsNotBest(unittest.TestCase):
    """A metric NaN on every series must stay NaN in avg_metrics_weighted, not 0."""

    def test_all_nan_custom_metric_ranks_last(self):
        from autots.evaluator.auto_model import generate_score

        index = pd.date_range("2024-01-01", periods=12, freq="D")
        rng = np.random.default_rng(0)
        actual = pd.DataFrame(
            rng.normal(10, 1, (12, 3)), index=index, columns=list("abc")
        )
        df_train = pd.DataFrame(rng.normal(10, 1, (40, 3)), columns=list("abc"))
        prediction = PredictionObject(
            forecast=actual + 0.5,
            upper_forecast=actual + 2,
            lower_forecast=actual - 2,
            prediction_interval=0.9,
        )
        prediction.evaluate(actual, df_train=df_train, custom_metric=NaNMetric())
        self.assertTrue(np.isnan(prediction.avg_metrics_weighted["custom"]))
        # metrics with values are unchanged by the min_count rule
        self.assertAlmostEqual(prediction.avg_metrics_weighted["mae"], 0.5)

        results = pd.DataFrame(
            {
                "ID": ["diverged", "good"],
                "TotalRuntimeSeconds": [1.0, 1.0],
                "smape": [200.0, 10.0],
                "smape_weighted": [200.0, 10.0],
                "custom_weighted": [prediction.avg_metrics_weighted["custom"], 0.7],
            }
        )
        score = generate_score(results, {"custom_weighting": 1}, 0.9)
        self.assertGreater(score.iloc[0], score.iloc[1])


class TestWeightedMetricDenominator(unittest.TestCase):
    """Series a model leaves NaN must not deflate its weighted metric."""

    def test_nan_interval_series_does_not_lower_spl(self):
        index = pd.date_range("2024-01-01", periods=12, freq="D")
        rng = np.random.default_rng(0)
        actual = pd.DataFrame(
            rng.normal(10, 1, (12, 4)), index=index, columns=list("abcd")
        )
        df_train = pd.DataFrame(rng.normal(10, 1, (40, 4)), columns=list("abcd"))
        forecast = actual + 0.5
        upper, lower = forecast + 0.2, forecast - 0.2

        def evaluate(upper_forecast, lower_forecast):
            prediction = PredictionObject(
                forecast=forecast,
                upper_forecast=upper_forecast,
                lower_forecast=lower_forecast,
                prediction_interval=0.9,
            )
            prediction.evaluate(actual, df_train=df_train)
            return prediction

        full = evaluate(upper, lower)
        nan_upper, nan_lower = upper.copy(), lower.copy()
        nan_upper[["c", "d"]] = np.nan
        nan_lower[["c", "d"]] = np.nan
        partial = evaluate(nan_upper, nan_lower)
        per_series_spl = full.per_series_metrics.loc["spl"]
        # the weighted spl is the mean over the series that have one
        self.assertAlmostEqual(
            partial.avg_metrics_weighted["spl"], per_series_spl[["a", "b"]].mean()
        )
        np.testing.assert_allclose(
            full.avg_metrics_weighted["spl"], per_series_spl.mean()
        )
        # unaffected metrics keep their full-panel value
        self.assertAlmostEqual(partial.avg_metrics_weighted["mae"], 0.5)


class TestSmapeBothZero(unittest.TestCase):
    """actual == forecast == 0 is zero error, not 0/0 = NaN."""

    def test_perfect_forecast_with_zero_actual_scores_zero(self):
        from autots.evaluator.metrics import smape

        actual = np.array([[0.0], [1.0], [2.0]])
        smape_value = smape(actual, actual.copy(), np.zeros_like(actual), nan_flag=False)
        self.assertEqual(smape_value[0], 0.0)
        # NaN actuals still propagate when nan handling is on
        actual_nan = np.array([[0.0], [np.nan], [2.0]])
        forecast = np.array([[0.0], [1.0], [3.0]])
        smape_nan = smape(
            actual_nan, forecast, np.abs(actual_nan - forecast), nan_flag=True
        )
        self.assertAlmostEqual(smape_nan[0], 200 * (1 / 5) / 2)

    def test_perfect_forecast_beats_biased_with_default_weights(self):
        from autots.evaluator.auto_model import generate_score

        weighting = {
            'smape_weighting': 5,
            'mae_weighting': 2,
            'rmse_weighting': 2,
            'made_weighting': 0.05,
            'spl_weighting': 3,
            'contour_weighting': 0.01,
            'runtime_weighting': 0.01,
            'oda_weighting': 0.001,
            'wasserstein_weighting': 0.01,
        }
        index = pd.date_range("2024-01-01", periods=3, freq="D")
        actual = pd.DataFrame({"a": [0.0, 1.0, 2.0]}, index=index)
        df_train = pd.DataFrame({"a": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]})
        rows = []
        for model_id, shift in (("perfect", 0.0), ("biased", 1.0)):
            prediction = PredictionObject(
                forecast=actual + shift,
                upper_forecast=actual + shift + 1,
                lower_forecast=actual + shift - 1,
                prediction_interval=0.9,
            )
            prediction.evaluate(actual, df_train=df_train)
            row = {
                f"{name}_weighted": value
                for name, value in prediction.avg_metrics_weighted.items()
            }
            row.update(
                {"ID": model_id, "TotalRuntimeSeconds": 1.0, "smape": row["smape_weighted"]}
            )
            rows.append(row)
        score = generate_score(pd.DataFrame(rows), weighting, 0.9)
        self.assertTrue(np.isfinite(score).all())
        self.assertLess(score.iloc[0], score.iloc[1])


class TestGenerateScoreReferenceScale(unittest.TestCase):
    """Invalid custom-metric penalties must not set the runtime reference scale."""

    def test_invalid_models_do_not_reorder_valid_ones(self):
        from autots.evaluator.auto_model import generate_score

        weighting = {"custom_weighting": 1, "runtime_weighting": 0.01}
        valid = pd.DataFrame(
            {
                "ID": ["A", "B"],
                "TotalRuntimeSeconds": [30.0, 1.0],
                "smape": [10.0, 10.0],
                "smape_weighted": [10.0, 10.0],
                "custom_weighted": [1.0, 1.1],
            }
        )
        invalid = pd.DataFrame(
            {
                "ID": ["X", "Y"],
                "TotalRuntimeSeconds": [5.0, 5.0],
                "smape": [10.0, 10.0],
                "smape_weighted": [10.0, 10.0],
                "custom_weighted": [np.nan, np.inf],
            }
        )
        alone = generate_score(valid, weighting, 0.9)
        mixed = generate_score(pd.concat([valid, invalid], ignore_index=True), weighting, 0.9)
        np.testing.assert_allclose(mixed.iloc[:2].to_numpy(), alone.to_numpy())
        self.assertLess(mixed.iloc[0], mixed.iloc[1])
        self.assertTrue((mixed.iloc[2:] > mixed.iloc[:2].max()).all())


class TestGenerateScoreDegenerateMetrics(unittest.TestCase):
    """All-zero or all-missing weighted metrics must not poison the score."""

    def _results(self, mae_values):
        return pd.DataFrame(
            {
                "ID": ["A", "B"],
                "TotalRuntimeSeconds": [1.0, 1.0],
                # smape disagrees with custom so a silent smape fallback is visible
                "smape": [5.0, 1.0],
                "smape_weighted": [5.0, 1.0],
                "mae_weighted": mae_values,
                "custom_weighted": [1.0, 2.0],
            }
        )

    def test_all_zero_and_all_missing_mae_do_not_fall_back_to_smape(self):
        from autots.evaluator.auto_model import generate_score

        weighting = {"mae_weighting": 1, "custom_weighting": 1, "smape_weighting": 0}
        for mae_values in ([0.0, 0.0], [np.nan, np.nan]):
            score = generate_score(self._results(mae_values), weighting, 0.9)
            self.assertTrue(np.isfinite(score).all(), mae_values)
            self.assertLess(score.iloc[0], score.iloc[1], mae_values)

    def test_partially_missing_metric_marks_only_that_model(self):
        from autots.evaluator.auto_model import generate_score

        weighting = {"mae_weighting": 1, "smape_weighting": 1}
        score = generate_score(self._results([np.nan, 1.0]), weighting, 0.9)
        self.assertTrue(np.isnan(score.iloc[0]))
        self.assertTrue(np.isfinite(score.iloc[1]))

    def test_scaled_metric_is_unchanged_for_ordinary_values(self):
        from autots.evaluator.auto_model import _scale_minimizing_metric

        scaled = _scale_minimizing_metric(
            pd.Series([2.0, 4.0, 0.0]), pd.Series([2.0, 4.0, 0.0])
        )
        np.testing.assert_allclose(scaled.to_numpy(), [1.0, 2.0, 0.0])


class TestContainment(unittest.TestCase):
    def test_containment_ignores_nan_actuals(self):
        """NaN actuals are missing data, not interval misses."""
        actual = np.array([[1.0, np.nan], [2.0, np.nan], [np.nan, np.nan], [4.0, np.nan]])
        lower = np.zeros((4, 2))
        upper = np.full((4, 2), 10.0)
        result = containment(lower, upper, actual)
        # every observed actual is inside the interval
        self.assertEqual(result[0], 1.0)
        # no observed actuals at all -> NaN, not 0
        self.assertTrue(np.isnan(result[1]))

    def test_containment_without_nan_unchanged(self):
        actual = np.array([[1.0], [20.0], [3.0], [4.0]])
        result = containment(np.zeros((4, 1)), np.full((4, 1), 10.0), actual)
        self.assertEqual(result[0], 0.75)
