"""Tests for statsmodels-based forecasting models."""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

from autots.models.statsmodels import ARDL, VAR  # noqa: E402


class TestARDL(unittest.TestCase):
    """Test cases for ARDL model."""

    def setUp(self):
        """Create sample data for testing."""
        np.random.seed(42)
        dates = pd.date_range(start='2020-01-01', periods=100, freq='D')
        self.data_single = pd.DataFrame(
            {
                'series1': np.random.randn(100).cumsum() + 10,
            },
            index=dates,
        )

        self.data_multi = pd.DataFrame(
            {
                'series1': np.random.randn(100).cumsum() + 10,
                'series2': np.random.randn(100).cumsum() + 20,
            },
            index=dates,
        )

    def test_ardl_basic_fit_predict(self):
        """Test basic ARDL fit and predict."""
        model = ARDL(lags=1, trend='c', order=0, verbose=0)
        model.fit(self.data_single)
        prediction = model.predict(forecast_length=14)

        self.assertEqual(prediction.forecast.shape, (14, 1))
        self.assertEqual(len(prediction.forecast.columns), 1)
        self.assertIsNotNone(prediction.upper_forecast)
        self.assertIsNotNone(prediction.lower_forecast)

    def test_ardl_list_regression_type(self):
        """Test ARDL with list of regression types."""
        model = ARDL(
            regression_type=['common_fourier_rw', 'holiday'],
            lags=1,
            order=1,
            holiday_country='US',
            verbose=0,
        )
        model.fit(self.data_multi)

        # Check that regressor_train was created
        self.assertIsNotNone(model.regressor_train)

        # Check that it has multiple columns (combined features)
        self.assertGreater(model.regressor_train.shape[1], 1)

        # Make prediction
        prediction = model.predict(forecast_length=14)
        self.assertEqual(prediction.forecast.shape, (14, 2))

    def test_ardl_list_regression_feature_combination(self):
        """Test that list regression types combine features correctly."""
        # Test with combined regression types
        model_combined = ARDL(
            regression_type=['common_fourier_rw', 'holiday'],
            lags=1,
            order=1,
            holiday_country='US',
            verbose=0,
        )
        model_combined.fit(self.data_single)

        # Test individual regression types
        model_fourier = ARDL(
            regression_type='common_fourier_rw', lags=1, order=1, verbose=0
        )
        model_fourier.fit(self.data_single)

        model_holiday = ARDL(
            regression_type='holiday', lags=1, order=0, holiday_country='US', verbose=0
        )
        model_holiday.fit(self.data_single)

        # Combined should have sum of individual feature counts
        expected_cols = (
            model_fourier.regressor_train.shape[1]
            + model_holiday.regressor_train.shape[1]
        )
        self.assertEqual(model_combined.regressor_train.shape[1], expected_cols)

    def test_ardl_list_regression_prediction(self):
        """Test that predictions work with list regression types."""
        model = ARDL(
            regression_type=['common_fourier_rw', 'holiday'],
            lags=2,
            trend='c',
            order=1,
            causal=False,
            holiday_country='US',
            verbose=0,
        )
        model.fit(self.data_multi)

        forecast_length = 30
        prediction = model.predict(forecast_length=forecast_length)

        # Check forecast shape
        self.assertEqual(prediction.forecast.shape[0], forecast_length)
        self.assertEqual(prediction.forecast.shape[1], 2)

        # Check that forecast values are not NaN
        self.assertFalse(prediction.forecast.isna().any().any())

        # Check prediction intervals exist
        self.assertIsNotNone(prediction.upper_forecast)
        self.assertIsNotNone(prediction.lower_forecast)
        self.assertEqual(prediction.upper_forecast.shape, prediction.forecast.shape)
        self.assertEqual(prediction.lower_forecast.shape, prediction.forecast.shape)

    def test_ardl_get_params_with_list(self):
        """Test that get_params correctly returns list regression type."""
        model = ARDL(
            regression_type=['common_fourier_rw', 'holiday'],
            lags=2,
            trend='c',
            order=1,
            verbose=0,
        )

        params = model.get_params()

        self.assertIsInstance(params['regression_type'], list)
        self.assertIn('common_fourier_rw', params['regression_type'])
        self.assertIn('holiday', params['regression_type'])
        self.assertEqual(params['lags'], 2)
        self.assertEqual(params['trend'], 'c')
        self.assertEqual(params['order'], 1)

    def test_ardl_get_new_params_can_generate_list(self):
        """Test that get_new_params can generate list regression types."""
        model = ARDL(verbose=0)

        # Try multiple times since it's random
        found_list = False
        for _ in range(20):
            params = model.get_new_params()
            if isinstance(params['regression_type'], list):
                found_list = True
                self.assertGreater(len(params['regression_type']), 1)
                break

        # Should find at least one list in 20 tries (20% probability each)
        self.assertTrue(
            found_list,
            "get_new_params should occasionally generate list regression types",
        )

    def test_ardl_single_regression_type(self):
        """Test ARDL with single regression type still works."""
        # Test holiday only
        model_holiday = ARDL(
            regression_type='holiday', lags=1, order=0, holiday_country='US', verbose=0
        )
        model_holiday.fit(self.data_single)
        prediction = model_holiday.predict(forecast_length=7)
        self.assertEqual(prediction.forecast.shape, (7, 1))

        # Test datepart method
        model_datepart = ARDL(
            regression_type='common_fourier_rw', lags=1, order=1, verbose=0
        )
        model_datepart.fit(self.data_single)
        prediction = model_datepart.predict(forecast_length=7)
        self.assertEqual(prediction.forecast.shape, (7, 1))

        # Test None
        model_none = ARDL(regression_type=None, lags=1, order=0, verbose=0)
        model_none.fit(self.data_single)
        self.assertIsNone(model_none.regressor_train)
        prediction = model_none.predict(forecast_length=7)
        self.assertEqual(prediction.forecast.shape, (7, 1))

    def test_ardl_list_with_none_ignored(self):
        """Test that None in list is properly ignored."""
        model = ARDL(
            regression_type=['common_fourier_rw', None, 'holiday'],
            lags=1,
            order=1,
            holiday_country='US',
            verbose=0,
        )
        model.fit(self.data_single)

        # Should still create combined regressor
        self.assertIsNotNone(model.regressor_train)
        self.assertGreater(model.regressor_train.shape[1], 1)

    def test_ardl_multivariate_forecast(self):
        """Test ARDL forecasting multiple series."""
        model = ARDL(
            regression_type=['common_fourier_rw', 'holiday'],
            lags=2,
            trend='c',
            order=1,
            holiday_country='US',
            verbose=0,
            n_jobs=1,
        )

        # Create data with 2 series
        model.fit(self.data_multi)
        prediction = model.predict(forecast_length=14)

        # Should forecast both series
        self.assertEqual(len(prediction.forecast.columns), 2)
        self.assertIn('series1', prediction.forecast.columns)
        self.assertIn('series2', prediction.forecast.columns)


class TestVAR(unittest.TestCase):
    """VAR preserves requested maxlags and refits zero-lag results at lag 1."""

    def make_panel(self, n_rows, n_series, random_walk):
        rng = np.random.default_rng(0)
        values = rng.normal(size=(n_rows, n_series))
        if random_walk:
            values = values.cumsum(axis=0)
        dates = pd.date_range(start='2020-01-01', periods=n_rows, freq='D')
        return pd.DataFrame(values + 50, index=dates)

    def assert_forecasts_at_lag_one(self, model, n_series):
        prediction = model.predict(forecast_length=7)
        self.assertEqual(model.model.k_ar, 1)
        self.assertEqual(prediction.forecast.shape, (7, n_series))
        self.assertTrue(np.isfinite(prediction.forecast.to_numpy()).all())
        self.assertTrue(np.isfinite(prediction.upper_forecast.to_numpy()).all())

    def test_wide_panel_rejects_infeasible_maxlags(self):
        # Infeasible lag requests must surface instead of being silently capped.
        model = VAR(maxlags=15, ic='aic')
        model.fit(self.make_panel(30, 14, random_walk=True))
        with self.assertRaisesRegex(ValueError, 'maxlags'):
            model.predict(forecast_length=7)

    def test_ic_selecting_zero_lags_refits(self):
        # aic picks 0 lags on white noise
        model = VAR(maxlags=5, ic='aic')
        model.fit(self.make_panel(200, 3, random_walk=False))
        self.assert_forecasts_at_lag_one(model, 3)


class TestSeriesIsolation(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2024-01-01", periods=50, freq="D")
        self.trend = np.linspace(5, 15, len(self.dates))

    def test_glm_zero_constant_and_empty_targets_do_not_change_peer(self):
        from autots.models.statsmodels import GLM

        panel = pd.DataFrame(
            {"zero": 0.0, "constant": 4.5, "empty": np.nan, "peer": self.trend},
            index=self.dates,
        )
        panel.iloc[:5, 1] = np.nan
        for family in ("Gaussian", "Gamma"):
            with self.subTest(family=family):
                model = GLM(family=family).fit(panel.copy())
                forecast = model.predict(3).forecast
                np.testing.assert_array_equal(forecast.zero, 0)
                np.testing.assert_array_equal(forecast.constant, 4.5)
                self.assertTrue(forecast["empty"].isna().all())
                self.assertTrue(np.isfinite(forecast.peer).all())
                peer = GLM(family=family).fit(panel[["peer"]]).predict(3).forecast
                pd.testing.assert_series_equal(forecast.peer, peer.peer)
                pd.testing.assert_frame_equal(model.df_train, panel)

    def test_gaussian_glm_keeps_zero_observations(self):
        from autots.models.statsmodels import GLM

        panel = pd.DataFrame({"binary": np.arange(50) % 2}, index=self.dates)
        forecast = GLM().fit(panel).predict(1, just_point_forecast=True)
        self.assertAlmostEqual(forecast.iloc[0, 0], 0.5, delta=0.01)

    def test_ets_limits_seasonality_to_observed_cycles(self):
        from autots.models.statsmodels import ETS

        panel = pd.DataFrame(
            {"peer": self.trend, "zeros": self.trend, "late": self.trend, "empty": np.nan},
            index=self.dates,
        )
        panel.iloc[0, 1] = 0
        panel.iloc[:10, 2] = np.nan
        panel.iloc[30, 2] = np.nan
        model = ETS(trend="multiplicative", seasonal="multiplicative", seasonal_periods=28)
        forecast = model.fit(panel).predict(3).forecast
        self.assertTrue(forecast["empty"].isna().all())
        self.assertTrue((forecast[["peer", "zeros", "late"]] > 0).all().all())
        expected = ETS(trend="multiplicative").fit(panel[["peer"]]).predict(3)
        pd.testing.assert_series_equal(forecast.peer, expected.forecast.peer)
        self.assertEqual(model.seasonal_periods, 28)
        self.assertEqual(model.trend, "multiplicative")


if __name__ == '__main__':
    unittest.main()
