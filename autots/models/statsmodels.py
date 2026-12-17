"""Statsmodels based forecasting models.

Statsmodels documentation can be a bit confusing.
And it seems standard at first, but each model likes to do things differently.
For example: exog, exog_oos, and exog_fc all sometimes mean the same thing
"""

import datetime
import warnings
import random
from statistics import NormalDist
import numpy as np
import pandas as pd
from autots.models.base import ModelObject, PredictionObject
from autots.tools.probabilistic import Point_to_Probability
from autots.tools.seasonal import (
    date_part,
    seasonal_int,
    date_part_methods,
    base_seasonalities,
)
from autots.tools.changepoints import (
    create_changepoint_features,
    changepoint_fcst_from_last_row,
)
from autots.tools.holiday import holiday_flag

# these are optional packages
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
except Exception:
    SARIMAX = None
try:
    from statsmodels.genmod.generalized_linear_model import GLM as SM_GLM
except Exception:
    SM_GLM = None
try:
    from joblib import Parallel, delayed

    joblib_present = True
except Exception:
    joblib_present = False


class GLS(ModelObject):
    """Simple linear regression from statsmodels

    Args:
        name (str): String to identify class
        frequency (str): String alias of datetime index frequency or else 'infer'
        prediction_interval (float): Confidence interval for probabilistic forecast

    """

    def __init__(
        self,
        name: str = "GLS",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        holiday_country: str = 'US',
        random_seed: int = 2020,
        changepoint_spacing: int = None,
        changepoint_distance_end: int = None,
        constant: bool = False,
        **kwargs,
    ):
        ModelObject.__init__(
            self,
            name,
            frequency,
            prediction_interval,
            holiday_country=holiday_country,
            random_seed=random_seed,
        )
        self.changepoint_spacing = changepoint_spacing
        self.changepoint_distance_end = changepoint_distance_end
        self.constant = constant

    def fit(self, df, future_regressor=None):
        """Train algorithm given data supplied

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """
        from statsmodels.regression.linear_model import GLS

        df = self.basic_profile(df)
        self.df_train = df
        Xf = pd.to_numeric(df.index, errors='coerce', downcast='integer').values
        if self.constant:
            Xf = np.concatenate(
                (Xf.reshape(-1, 1), np.ones_like(Xf).reshape(-1, 1)), axis=1
            )
        if self.changepoint_spacing is not None:
            if self.changepoint_distance_end is None:
                changepoint_distance_end = self.changepoint_spacing
            else:
                changepoint_distance_end = self.changepoint_distance_end
            x_t = create_changepoint_features(
                self.df_train.index,
                changepoint_spacing=self.changepoint_spacing,
                changepoint_distance_end=changepoint_distance_end,
            )
            self.last_row = x_t.iloc[-1]
            if Xf.ndim == 1:
                Xf = np.concatenate((Xf.reshape(-1, 1), x_t.to_numpy()), axis=1)
            else:
                Xf = np.concatenate((Xf, x_t.to_numpy()), axis=1)
        self.X = Xf
        self.model = GLS(df.values, Xf, missing='drop').fit()
        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def predict(
        self, forecast_length: int, future_regressor=None, just_point_forecast=False
    ):
        """Generates forecast data immediately following dates of index supplied to .fit()

        Args:
            forecast_length (int): Number of periods of data to forecast ahead
            regressor (numpy.Array): additional regressor, not used
            just_point_forecast (bool): If True, return a pandas.DataFrame of just point forecasts

        Returns:
            Either a PredictionObject of forecasts and metadata, or
            if just_point_forecast == True, a dataframe of point forecasts
        """
        predictStartTime = datetime.datetime.now()
        index = self.create_forecast_index(forecast_length=forecast_length)
        Xf = pd.to_numeric(index, errors='coerce', downcast='integer').values
        if self.constant:
            Xf = np.concatenate(
                (Xf.reshape(-1, 1), np.ones_like(Xf).reshape(-1, 1)), axis=1
            )
        if self.changepoint_spacing is not None:
            # this a funny little hack for making a dataframe from a row
            x_tf = changepoint_fcst_from_last_row(self.last_row, int(forecast_length))
            if Xf.ndim == 1:
                Xf = np.concatenate((Xf.reshape(-1, 1), x_tf.to_numpy()), axis=1)
            else:
                Xf = np.concatenate((Xf, x_tf.to_numpy()), axis=1)
        self.Xf = Xf
        forecast = self.model.predict(Xf)
        df = pd.DataFrame(forecast, columns=self.column_names, index=index)
        if just_point_forecast:
            return df
        else:
            upper_forecast, lower_forecast = Point_to_Probability(
                self.df_train,
                df,
                method='inferred_normal',
                prediction_interval=self.prediction_interval,
            )

            predict_runtime = datetime.datetime.now() - predictStartTime
            prediction = PredictionObject(
                model_name=self.name,
                forecast_length=forecast_length,
                forecast_index=df.index,
                forecast_columns=df.columns,
                lower_forecast=lower_forecast,
                forecast=df,
                upper_forecast=upper_forecast,
                prediction_interval=self.prediction_interval,
                predict_runtime=predict_runtime,
                fit_runtime=self.fit_runtime,
                model_parameters=self.get_params(),
            )

            return prediction

    def get_new_params(self, method: str = 'random'):
        """Returns dict of new parameters for parameter tuning"""
        return {
            "changepoint_spacing": random.choices(
                [None, 6, 28, 60, 90, 180, 360, 5040],
                [0.6, 0.05, 0.1, 0.1, 0.1, 0.2, 0.1, 0.2],
            )[0],
            "changepoint_distance_end": random.choices(
                [None, 6, 28, 60, 90, 180, 360, 5040],
                [0.6, 0.1, 0.1, 0.1, 0.1, 0.2, 0.1, 0.2],
            )[0],
            "constant": random.choices([True, False], [0.5, 0.5])[0],
        }

    def get_params(self):
        """Return dict of current parameters"""
        return {
            "changepoint_spacing": self.changepoint_spacing,
            "changepoint_distance_end": self.changepoint_distance_end,
            "constant": self.constant,
        }


def glm_family_instance(family):
    """Map a family name to a statsmodels family object.

    Returns None for Gaussian (and any unknown name), which statsmodels treats as its default.
    """
    name = str(family).lower()
    if name == 'poisson':
        from statsmodels.genmod.families.family import Poisson

        return Poisson()
    if name == 'binomial':
        from statsmodels.genmod.families.family import Binomial

        return Binomial()
    if name == 'negativebinomial':
        from statsmodels.genmod.families.family import NegativeBinomial

        return NegativeBinomial()
    if name == 'tweedie':
        from statsmodels.genmod.families.family import Tweedie

        return Tweedie()
    if name == 'gamma':
        from statsmodels.genmod.families.family import Gamma

        return Gamma()
    return None


# statsmodels raises PerfectSeparationError (not a ValueError subclass) on separable binomial/poisson fits
try:
    from statsmodels.tools.sm_exceptions import PerfectSeparationError
except Exception:
    PerfectSeparationError = ValueError


def glm_forecast_by_column(current_series, X, Xf, args):
    """Run one series of GLM and return prediction.

    Failures are isolated to the series: a column that cannot be fit gets a NaN forecast
    so the rest of the batch still forecasts. A constant series is forecast directly as its
    constant, because statsmodels' first deviance guess is NaN for a zero-variance target.
    """
    series_name = current_series.name
    family = args['family']
    # GLM.fit collapses verbose to a bool (original verbose > 1 becomes True)
    verbose = args['verbose']
    values = current_series.to_numpy(dtype=float, na_value=np.nan)
    finite_values = values[np.isfinite(values)]
    # Keep zeros in count and binary targets. Gamma requires positive values,
    # so retain its existing substitution except on an entirely zero series.
    if str(family).lower() == 'gamma' and np.any(finite_values == 0):
        nonzero = finite_values[finite_values != 0]
        if nonzero.size:
            values = np.where(values == 0, np.min(np.abs(nonzero)), values)
            finite_values = values[np.isfinite(values)]
    if not finite_values.size:
        Pred = np.full(len(Xf), np.nan)
    elif finite_values.min() == finite_values.max():
        Pred = np.full(len(Xf), finite_values[0])
    else:
        try:
            model = SM_GLM(
                values, X, family=glm_family_instance(family), missing='drop'
            ).fit(disp=verbose)
        except (
            ValueError,
            np.linalg.LinAlgError,
            FloatingPointError,
            PerfectSeparationError,
        ) as error:
            if verbose:
                print(
                    f"GLM failed for series {series_name} with family {family}, "
                    f"returning NaN forecast: {error}"
                )
            Pred = np.full(len(Xf), np.nan)
        else:
            # A mismatched forecast design affects every series and must surface.
            Pred = model.predict(Xf)
    Pred = pd.Series(Pred)
    Pred.name = series_name
    return Pred


class GLM(ModelObject):
    """Simple linear regression from statsmodels

    Args:
        name (str): String to identify class
        frequency (str): String alias of datetime index frequency or else 'infer'
        prediction_interval (float): Confidence interval for probabilistic forecast
        regression_type (str): type of regression (None, 'User')

    """

    def __init__(
        self,
        name: str = "GLM",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        holiday_country: str = 'US',
        random_seed: int = 2020,
        regression_type: str = None,
        family='Gaussian',
        constant: bool = False,
        changepoint_spacing: int = None,
        verbose: int = 1,
        n_jobs: int = None,
        **kwargs,
    ):
        ModelObject.__init__(
            self,
            name,
            frequency,
            prediction_interval,
            regression_type=regression_type,
            holiday_country=holiday_country,
            random_seed=random_seed,
            verbose=verbose,
            n_jobs=n_jobs,
        )
        self.family = family
        self.constant = constant
        self.changepoint_spacing = changepoint_spacing

    def fit(self, df, future_regressor=None):
        """Train algorithm given data supplied

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """

        df = self.basic_profile(df)
        self.df_train = df
        if self.verbose > 1:
            self.verbose = True
        else:
            self.verbose = False
        if self.regression_type in ['User', 'user']:
            if future_regressor is None:
                raise ValueError("regression_type=user and no future_regressor passed")
            else:
                self.future_regressor_train = future_regressor
        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def predict(
        self, forecast_length: int, future_regressor=None, just_point_forecast=False
    ):
        """Generates forecast data immediately following dates of index supplied to .fit()

        Args:
            forecast_length (int): Number of periods of data to forecast ahead
            regressor (numpy.Array): additional regressor, not used
            just_point_forecast (bool): If True, return a pandas.DataFrame of just point forecasts

        Returns:
            Either a PredictionObject of forecasts and metadata, or
            if just_point_forecast == True, a dataframe of point forecasts
        """
        predictStartTime = datetime.datetime.now()
        test_index = self.create_forecast_index(forecast_length=forecast_length)

        if self.regression_type == 'datepart':
            X = date_part(self.df_train.index, method='expanded').to_numpy()
        elif self.regression_type in base_seasonalities or isinstance(
            self.regression_type, list
        ):
            X = date_part(self.df_train.index, method=self.regression_type).to_numpy()
        else:
            X = pd.to_numeric(
                self.df_train.index, errors='coerce', downcast='integer'
            ).to_numpy()
        if self.changepoint_spacing is not None:
            x_t = create_changepoint_features(
                self.df_train.index,
                changepoint_spacing=self.changepoint_spacing,
                changepoint_distance_end=self.changepoint_spacing,
            )
            if X.ndim == 1:
                X = np.concatenate((X.reshape(-1, 1), x_t.to_numpy()), axis=1)
            else:
                X = np.concatenate((X, x_t.to_numpy()), axis=1)
        if self.constant in [True, 'True', 'true']:
            from statsmodels.tools import add_constant

            X = add_constant(X, has_constant='add')
        if self.regression_type in ['User', 'user']:
            if self.future_regressor_train.ndim == 1:
                self.future_regressor_train = np.array(
                    self.future_regressor_train
                ).reshape(-1, 1)
            if X.ndim == 1:
                X = X.reshape(-1, 1)
            X = np.concatenate((X, self.future_regressor_train), axis=1)

        if self.regression_type == 'datepart':
            Xf = date_part(test_index, method='expanded').to_numpy()
        elif self.regression_type in base_seasonalities or isinstance(
            self.regression_type, list
        ):
            Xf = date_part(test_index, method=self.regression_type).to_numpy()
        else:
            Xf = pd.to_numeric(
                test_index, errors='coerce', downcast='integer'
            ).to_numpy()

        if self.changepoint_spacing is not None:
            # this a funny little hack for making a dataframe from a row
            x_tf = changepoint_fcst_from_last_row(x_t.iloc[-1], int(forecast_length))
            if Xf.ndim == 1:
                Xf = np.concatenate((Xf.reshape(-1, 1), x_tf.to_numpy()), axis=1)
            else:
                Xf = np.concatenate((Xf, x_tf.to_numpy()), axis=1)
        if self.constant in [True, 'True', 'true']:
            Xf = add_constant(Xf, has_constant='add')
        if self.regression_type in ['User', 'user']:
            if future_regressor.ndim == 1:
                future_regressor = np.array(future_regressor).reshape(-1, 1)
            if Xf.ndim == 1:
                Xf = Xf.reshape(-1, 1)
            Xf = np.concatenate((Xf, future_regressor), axis=1)

        parallel = True
        cols = self.df_train.columns.tolist()
        df = self.df_train
        args = {
            'family': self.family,
            'verbose': self.verbose,
        }
        if self.verbose:
            pool_verbose = 1
        else:
            pool_verbose = 0

        if self.n_jobs in [None, 0, 1] or len(cols) < 4:
            parallel = False
        elif not joblib_present:
            parallel = False
        # joblib multiprocessing to loop through series
        if parallel:
            # dynamic timeout: minimum 300s, budget of 120s per series divided by n_jobs
            timeout_value = max(300, int(120 * len(cols) / self.n_jobs))
            df_list = Parallel(
                n_jobs=self.n_jobs, verbose=pool_verbose, timeout=timeout_value
            )(
                delayed(glm_forecast_by_column)(
                    current_series=df[col],
                    X=X,
                    Xf=Xf,
                    args=args,
                )
                for col in cols
            )
            df_forecast = pd.concat(df_list, axis=1)
        else:
            df_list = []
            for col in cols:
                df_list.append(glm_forecast_by_column(df[col], X, Xf, args))
            df_forecast = pd.concat(df_list, axis=1)
        df_forecast.index = test_index

        if just_point_forecast:
            return df_forecast
        else:
            upper_forecast, lower_forecast = Point_to_Probability(
                self.df_train,
                df_forecast,
                method='inferred_normal',
                prediction_interval=self.prediction_interval,
            )

            predict_runtime = datetime.datetime.now() - predictStartTime
            prediction = PredictionObject(
                model_name=self.name,
                forecast_length=forecast_length,
                forecast_index=df_forecast.index,
                forecast_columns=df_forecast.columns,
                lower_forecast=lower_forecast,
                forecast=df_forecast,
                upper_forecast=upper_forecast,
                prediction_interval=self.prediction_interval,
                predict_runtime=predict_runtime,
                fit_runtime=self.fit_runtime,
                model_parameters=self.get_params(),
            )

            return prediction

    def get_new_params(self, method: str = 'random'):
        """Return dict of new parameters for parameter tuning."""
        family_choice = random.choices(
            [
                'Gaussian',
                'Poisson',
                'Binomial',
                'NegativeBinomial',
                'Tweedie',
                'Gamma',
            ],
            [0.1, 0.3, 0.1, 0.3, 0.1, 0.1],
        )[0]
        constant_choice = random.choices([False, True], [0.95, 0.05])[0]
        if "regressor" in method:
            regression_type_choice = "User"
        else:
            regression_type_choice = random.choices(
                [None, 'datepart', 'User'], [0.4, 0.4, 0.2]
            )[0]
            if regression_type_choice == "datepart":
                regression_type_choice = random.choice(base_seasonalities)
        return {
            'family': family_choice,
            'constant': constant_choice,
            'regression_type': regression_type_choice,
            'changepoint_spacing': random.choices(
                [None, 30, 60, 180, 5040], [0.5, 0.1, 0.1, 0.1, 0.1]
            )[0],
        }

    def get_params(self):
        """Return dict of current parameters."""
        return {
            'family': self.family,
            'constant': self.constant,
            'regression_type': self.regression_type,
            'changepoint_spacing': self.changepoint_spacing,
        }


def ets_degrade_args_for_series(current_series, args):
    """Return a per-series copy of ETS args, degraded where the series cannot support the configured model.

    Why: statsmodels cannot fit a seasonal model with fewer than two full cycles, and
    multiplicative components are undefined for values <= 0. Fitting those anyway fails,
    and the per-series failure fallback then only repeats the last value. Degrading
    first keeps a real forecast. Other columns keep the configured model because each gets its own copy.
    """
    series_args = dict(args)
    values = current_series.to_numpy(dtype=float, na_value=np.nan)
    non_nan_count = int(np.count_nonzero(~np.isnan(values)))
    reasons = []
    seasonal_periods = args['seasonal_periods']
    if (
        args['seasonal'] is not None
        and seasonal_periods is not None
        and non_nan_count < 2 * seasonal_periods
    ):
        series_args['seasonal'] = None
        series_args['seasonal_periods'] = None
        reasons.append(
            f"seasonal removed, {non_nan_count} observations < 2 * {seasonal_periods}"
        )
    if np.any(values <= 0):
        for component in ['trend', 'seasonal']:
            if series_args[component] in ('multiplicative', 'mul'):
                series_args[component] = 'additive'
                reasons.append(f"{component} multiplicative -> additive, values <= 0")
    if reasons and args['verbose'] > 1:
        print(f"ETS degraded for series {current_series.name}: {'; '.join(reasons)}")
    return series_args


class ETS(ModelObject):
    """Exponential Smoothing from Statsmodels

    Args:
        name (str): String to identify class
        frequency (str): String alias of datetime index frequency or else 'infer'
        prediction_interval (float): Confidence interval for probabilistic forecast
        damped_trend (bool): passed through to statsmodel ETS (formerly just 'damped')
        trend (str): passed through to statsmodel ETS
        seasonal (bool): passed through to statsmodel ETS
        seasonal_periods (int): passed through to statsmodel ETS

    """

    def __init__(
        self,
        name: str = "ETS",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        damped_trend: bool = False,
        trend: str = None,
        seasonal: str = None,
        seasonal_periods: int = None,
        method: str = None,
        holiday_country: str = 'US',
        random_seed: int = 2020,
        verbose: int = 0,
        n_jobs: int = None,
        **kwargs,
    ):
        ModelObject.__init__(
            self,
            name,
            frequency,
            prediction_interval,
            holiday_country=holiday_country,
            random_seed=random_seed,
            verbose=verbose,
            n_jobs=n_jobs,
        )
        self.damped_trend = damped_trend
        self.trend = trend
        self.seasonal = seasonal
        if (seasonal not in ["additive", "multiplicative"]) or (
            seasonal_periods is None
        ):
            self.seasonal = None
            self.seasonal_periods = None
        else:
            self.seasonal_periods = abs(int(seasonal_periods))
        self.method = method

    def fit(self, df, future_regressor=None):
        """Train algorithm given data supplied

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """
        df = self.basic_profile(df)

        self.df_train = df
        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def predict(
        self, forecast_length: int, future_regressor=None, just_point_forecast=False
    ):
        """Generates forecast data immediately following dates of index supplied to .fit()

        Args:
            forecast_length (int): Number of periods of data to forecast ahead
            regressor (numpy.Array): additional regressor, not used
            just_point_forecast (bool): If True, return a pandas.DataFrame of just point forecasts

        Returns:
            Either a PredictionObject of forecasts and metadata, or
            if just_point_forecast == True, a dataframe of point forecasts
        """
        predictStartTime = datetime.datetime.now()

        test_index = self.create_forecast_index(forecast_length=forecast_length)
        parallel = True
        args = {
            'damped_trend': self.damped_trend,
            'trend': self.trend,
            'seasonal': self.seasonal,
            'seasonal_periods': self.seasonal_periods,
            'freq': self.frequency,
            'forecast_length': forecast_length,
            'verbose': self.verbose,
            "method": self.method,
        }

        cols = self.df_train.columns.tolist()
        if self.n_jobs in [None, 0, 1] or len(cols) < 4:
            parallel = False
        elif not joblib_present:
            parallel = False
        else:
            # dynamic timeout: minimum 300s, budget of 120s per series divided by n_jobs
            timeout_value = max(300, int(120 * len(cols) / self.n_jobs))

        # seems to perhaps be more stable when defined inside, unclear
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        def ets_forecast_by_column(current_series, args, test_index):
            """Run one series of ETS and return prediction."""
            series_name = current_series.name
            args = ets_degrade_args_for_series(current_series, args)
            if current_series.hasnans:
                # Count observations before filling. Dropping interior gaps would
                # shift the phase of the seasonal cycle and the forecast origin.
                first = current_series.first_valid_index()
                if first is None:
                    return pd.Series(np.nan, index=test_index, name=series_name)
                current_series = current_series.loc[first:].astype(float).interpolate()
                if len(current_series) == 1:
                    return pd.Series(current_series.iloc[0], index=test_index, name=series_name)
            with warnings.catch_warnings():
                if args['verbose'] < 2:
                    warnings.simplefilter("ignore")
                try:
                    # handle statsmodels 0.13 method changes
                    try:
                        esModel = ExponentialSmoothing(
                            current_series,
                            damped_trend=args['damped_trend'],
                            trend=args['trend'],
                            seasonal=args['seasonal'],
                            seasonal_periods=args['seasonal_periods'],
                            # initialization_method=None,
                            # freq=args['freq'],
                        )
                    except Exception as e:
                        if args['verbose'] > 1:
                            print(f"ETS error {repr(e)}")
                        esModel = ExponentialSmoothing(
                            current_series,
                            damped=args['damped_trend'],
                            trend=args['trend'],
                            seasonal=args['seasonal'],
                            seasonal_periods=args['seasonal_periods'],
                            # initialization_method='heuristic',  # estimated
                            freq=args['freq'],
                        )
                    esResult = esModel.fit(method=args["method"])
                    srt = current_series.shape[0]
                    esPred = esResult.predict(
                        start=srt, end=srt + args['forecast_length'] - 1
                    )
                    esPred = pd.Series(np.asarray(esPred), index=test_index)
                except Exception as e:
                    # one unfittable series shouldn't fail the rest of the batch
                    if args['verbose'] > 0:
                        print(
                            f"ETS failed on {series_name}, using its last value: {repr(e)}"
                        )
                    esPred, _, _ = last_value_fallback_forecast(
                        current_series, test_index
                    )
            esPred.name = series_name
            return esPred

        # joblib multiprocessing to loop through series
        if parallel:
            df_list = Parallel(n_jobs=self.n_jobs, timeout=timeout_value)(
                delayed(ets_forecast_by_column)(
                    self.df_train[col].astype(float), args, test_index
                )
                for col in cols
            )
            forecast = pd.concat(df_list, axis=1)
        else:
            df_list = []
            for col in cols:
                df_list.append(
                    ets_forecast_by_column(self.df_train[col], args, test_index)
                )
            forecast = pd.concat(df_list, axis=1)
        if just_point_forecast:
            return forecast
        else:
            upper_forecast, lower_forecast = Point_to_Probability(
                self.df_train,
                forecast,
                method='inferred_normal',
                prediction_interval=self.prediction_interval,
            )

            predict_runtime = datetime.datetime.now() - predictStartTime
            prediction = PredictionObject(
                model_name=self.name,
                forecast_length=forecast_length,
                forecast_index=test_index,
                forecast_columns=forecast.columns,
                lower_forecast=lower_forecast,
                forecast=forecast,
                upper_forecast=upper_forecast,
                prediction_interval=self.prediction_interval,
                predict_runtime=predict_runtime,
                fit_runtime=self.fit_runtime,
                model_parameters=self.get_params(),
            )

            return prediction

    def get_new_params(self, method: str = 'random'):
        """Return dict of new parameters for parameter tuning."""
        trend_list = ["additive", "multiplicative", None]
        trend_probability = [0.2, 0.2, 0.6]
        trend_choice = random.choices(trend_list, trend_probability)[0]
        if trend_choice in ["additive", "multiplicative"]:
            damped_choice = random.choice([True, False])
        else:
            damped_choice = False
        seasonal_list = ["additive", "multiplicative", None]
        seasonal_probability = [0.2, 0.2, 0.6]
        seasonal_choice = random.choices(seasonal_list, seasonal_probability)[0]
        if seasonal_choice in ["additive", "multiplicative"]:
            seasonal_period_choice = seasonal_int(
                small=True if method != "deep" else False
            )
        else:
            seasonal_period_choice = None
        parameter_dict = {
            'damped_trend': damped_choice,
            'trend': trend_choice,
            'seasonal': seasonal_choice,
            'seasonal_periods': seasonal_period_choice,
            'method': random.choices(
                [None, "SLSQP", "L-BFGS-B", "least_squares"], [0.3, 0.2, 0.2, 0.2]
            )[0],
        }
        return parameter_dict

    def get_params(self):
        """Return dict of current parameters."""
        parameter_dict = {
            'damped_trend': self.damped_trend,
            'trend': self.trend,
            'seasonal': self.seasonal,
            'seasonal_periods': self.seasonal_periods,
            'method': self.method,
        }
        return parameter_dict


def last_value_fallback_forecast(current_series, test_index, alpha=0.1):
    """Random walk forecast for a series whose own model fit failed.

    Zeros would pass the finite forecast check while being far from the series' level.
    A series with no observations returns NaN.

    Returns:
        (forecast, lower_forecast, upper_forecast) as pd.Series
    """
    observed = pd.Series(current_series).astype(float).dropna()
    horizon = np.arange(1, len(test_index) + 1)
    last_value = observed.iloc[-1] if len(observed) else np.nan
    step_std = observed.diff().std() if len(observed) > 2 else 0.0
    # an interval of 1.0 has no finite quantile, so the widest used is about 6 sigma
    quantile = min(1 - alpha / 2, 1 - 1e-9)
    margin = NormalDist().inv_cdf(quantile) * step_std * np.sqrt(horizon)
    forecast = pd.Series(last_value, index=test_index, dtype=float)
    return forecast, forecast - margin, forecast + margin


def arima_seek_the_oracle(current_series, args, series):
    try:
        with warnings.catch_warnings():
            # warnings.simplefilter("ignore", category='ConvergenceWarning')
            warnings.simplefilter("ignore")
            if args['regression_type'] in ["User", "Holiday"]:
                maModel = SARIMAX(
                    current_series,
                    order=args['order'],
                    freq=args['frequency'],
                    exog=args['regressor_train'],
                ).fit(maxiter=600, disp=args['verbose'])
            else:
                maModel = SARIMAX(
                    current_series, order=args['order'], freq=args['frequency']
                ).fit(maxiter=400, disp=args['verbose'])
            if args['regression_type'] in ["User", "Holiday"]:
                outer_forecasts = maModel.get_forecast(
                    steps=args['forecast_length'], exog=args['exog']
                )
            else:
                outer_forecasts = maModel.get_forecast(steps=args['forecast_length'])
            outer_forecasts_df = outer_forecasts.conf_int(alpha=args['alpha'])
            cforecast = outer_forecasts.summary_frame()['mean']
            clower_forecast = outer_forecasts_df.iloc[:, 0]
            cupper_forecast = outer_forecasts_df.iloc[:, 1]
    except Exception as e:
        # one unfittable series shouldn't fail the rest of the batch
        if args['verbose'] > 0:
            print(
                f"ARIMA failed on {current_series.name}, using its last value: {repr(e)}"
            )
        cforecast, clower_forecast, cupper_forecast = last_value_fallback_forecast(
            current_series, args['test_index'], alpha=args['alpha']
        )
    cforecast.name = current_series.name
    clower_forecast.name = current_series.name
    cupper_forecast.name = current_series.name
    return (cforecast, clower_forecast, cupper_forecast)


class ARIMA(ModelObject):
    """ARIMA from Statsmodels.

    Args:
        name (str): String to identify class
        frequency (str): String alias of datetime index frequency or else 'infer'
        prediction_interval (float): Confidence interval for probabilistic forecast
        p (int): is the number of autoregressive steps,
        d (int): is the number of differences needed for stationarity
        q (int): is the number of lagged forecast errors in the prediction.
        regression_type (str): type of regression (None, 'User', or 'Holiday')
        n_jobs (int): passed to joblib for multiprocessing. Set to none for context manager.

    """

    def __init__(
        self,
        name: str = "ARIMA",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        p: int = 0,
        d: int = 1,
        q: int = 0,
        regression_type: str = None,
        holiday_country: str = 'US',
        random_seed: int = 2020,
        verbose: int = 0,
        n_jobs: int = None,
        **kwargs,
    ):
        ModelObject.__init__(
            self,
            name,
            frequency,
            prediction_interval,
            regression_type=regression_type,
            holiday_country=holiday_country,
            random_seed=random_seed,
            verbose=verbose,
            n_jobs=n_jobs,
        )
        self.p = p
        self.d = d
        self.q = q
        self.order = (p, d, q)

    def fit(self, df, future_regressor=None):
        """Train algorithm given data supplied .

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """
        df = self.basic_profile(df)
        self.regressor_train = None
        method_str = str(self.regression_type).lower()
        if method_str == 'holiday':
            self.regressor_train = holiday_flag(
                df.index, country=self.holiday_country
            ).values
        elif method_str == "user":
            if future_regressor is None:
                raise ValueError(
                    "regression_type='User' but future_regressor not supplied"
                )
            else:
                self.regressor_train = future_regressor
        self.df_train = df

        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def predict(
        self, forecast_length: int, future_regressor=None, just_point_forecast=False
    ):
        """Generate forecast data immediately following dates of index supplied to .fit().

        Args:
            forecast_length (int): Number of periods of data to forecast ahead
            regressor (numpy.Array): additional regressor, not used
            just_point_forecast (bool): If True, return a pandas.DataFrame of just point forecasts

        Returns:
            Either a PredictionObject of forecasts and metadata, or
            if just_point_forecast == True, a dataframe of point forecasts
        """
        predictStartTime = datetime.datetime.now()

        test_index = self.create_forecast_index(forecast_length=forecast_length)
        alpha = 1 - self.prediction_interval
        if self.regression_type == 'Holiday':
            future_regressor = holiday_flag(test_index, country=self.holiday_country)
        if self.regression_type is not None:
            assert (
                future_regressor.shape[0] == forecast_length
            ), "regressor not equal to forecast length"
        if self.regression_type in ["User", "Holiday"]:
            if future_regressor.values.ndim == 1:
                exog = pd.DataFrame(future_regressor).values.reshape(-1, 1)
            else:
                exog = future_regressor.values
        else:
            exog = None

        args = {
            'order': self.order,
            'regression_type': self.regression_type,
            'regressor_train': self.regressor_train,
            'exog': exog,
            'frequency': self.frequency,
            'alpha': alpha,
            'verbose': self.verbose,
            'test_index': test_index,
            'forecast_length': forecast_length,
        }
        parallel = True
        cols = self.df_train.columns.tolist()
        if self.n_jobs in [0, 1] or len(cols) < 4:
            parallel = False
        elif not joblib_present:
            parallel = False
        # joblib multiprocessing to loop through series
        if parallel:
            verbs = 0 if self.verbose < 1 else self.verbose - 1
            # dynamic timeout: minimum 300s, budget of 120s per series divided by n_jobs
            timeout_value = max(300, int(120 * len(cols) / self.n_jobs))
            df_list = Parallel(
                n_jobs=self.n_jobs, verbose=(verbs), timeout=timeout_value
            )(
                delayed(arima_seek_the_oracle)(
                    current_series=self.df_train[col], args=args, series=col
                )
                for col in cols
            )
            complete = list(map(list, zip(*df_list)))
        else:
            df_list = []
            for col in cols:
                df_list.append(arima_seek_the_oracle(self.df_train[col], args, col))
            complete = list(map(list, zip(*df_list)))
        forecast = pd.concat(complete[0], axis=1)
        lower_forecast = pd.concat(complete[1], axis=1)
        upper_forecast = pd.concat(complete[2], axis=1)

        if just_point_forecast:
            return forecast
        else:
            predict_runtime = datetime.datetime.now() - predictStartTime
            prediction = PredictionObject(
                model_name=self.name,
                forecast_length=forecast_length,
                forecast_index=test_index,
                forecast_columns=forecast.columns,
                lower_forecast=lower_forecast,
                forecast=forecast,
                upper_forecast=upper_forecast,
                prediction_interval=self.prediction_interval,
                predict_runtime=predict_runtime,
                fit_runtime=self.fit_runtime,
                model_parameters=self.get_params(),
            )

            return prediction

    def get_new_params(self, method: str = 'random'):
        """Return dict of new parameters for parameter tuning.

        large p,d,q can be very slow (a p of 30 can take hours)
        """
        p_choice = random.choices(
            [0, 1, 2, 3, 4, 5, 7, 12],
            [0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.01],
        )[0]
        d_choice = random.choices([0, 1, 2, 3], [0.4, 0.3, 0.2, 0.1])[0]
        q_choice = random.choices(
            [0, 1, 2, 3, 4, 5, 7, 12],
            [0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.01],
        )[0]
        if "regressor" in method:
            regression_choice = "User"
        else:
            regression_list = [None, 'User', 'Holiday']
            regression_probability = [0.5, 0.3, 0.2]
            regression_choice = random.choices(regression_list, regression_probability)[
                0
            ]

        parameter_dict = {
            'p': p_choice,
            'd': d_choice,
            'q': q_choice,
            'regression_type': regression_choice,
        }
        return parameter_dict

    def get_params(self):
        """Return dict of current parameters."""
        parameter_dict = {
            'p': self.p,
            'd': self.d,
            'q': self.q,
            'regression_type': self.regression_type,
        }
        return parameter_dict


class UnobservedComponents(ModelObject):
    """UnobservedComponents from Statsmodels.

    Args:
        name (str): String to identify class
        frequency (str): String alias of datetime index frequency or else 'infer'
        prediction_interval (float): Confidence interval for probabilistic forecast
        model_kwargs (dict): additional model params to pass through underlying statsmodel

        regression_type (str): type of regression (None, 'User', or 'Holiday')

    """

    def __init__(
        self,
        name: str = "UnobservedComponents",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        regression_type: str = None,
        holiday_country: str = 'US',
        random_seed: int = 2020,
        verbose: int = 0,
        n_jobs: int = 1,
        level: str = "smooth trend",  # bool with other method
        trend: bool = False,
        cycle: bool = False,
        damped_cycle: bool = False,
        irregular: bool = False,
        autoregressive: int = None,
        stochastic_cycle: bool = False,
        stochastic_trend: bool = False,
        stochastic_level: bool = False,
        maxiter: int = 100,
        cov_type: str = "opg",
        method: str = "lbfgs",
        model_kwargs: dict = None,
        **kwargs,
    ):
        ModelObject.__init__(
            self,
            name,
            frequency,
            prediction_interval,
            regression_type=regression_type,
            holiday_country=holiday_country,
            random_seed=random_seed,
            verbose=verbose,
            n_jobs=n_jobs,
        )
        self.level = level
        self.trend = trend
        self.cycle = cycle
        self.damped_cycle = damped_cycle
        self.irregular = irregular
        self.stochastic_level = stochastic_level
        self.stochastic_cycle = stochastic_cycle
        self.stochastic_trend = stochastic_trend
        self.maxiter = maxiter
        self.cov_type = cov_type
        self.method = method
        self.autoregressive = autoregressive
        self.model_kwargs = model_kwargs if model_kwargs is not None else {}
        self.regressor_train = None

    def fit(self, df, future_regressor=None):
        """Train algorithm given data supplied

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """
        df = self.basic_profile(df)
        self.df_train = df

        if self.regression_type == 'Holiday':
            self.regressor_train = holiday_flag(
                df.index, country=self.holiday_country
            ).values
        else:
            if self.regression_type is not None:
                if future_regressor is None:
                    raise ValueError(
                        "regression_type='User' but no future_regressor supplied"
                    )
                elif (np.array(future_regressor).shape[0]) != (df.shape[0]):
                    self.regression_type = None
                else:
                    self.regressor_train = np.array(future_regressor)
        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def predict(
        self,
        forecast_length: int,
        future_regressor=None,
        just_point_forecast: bool = False,
    ):
        """Generate forecast data immediately following dates of index supplied to .fit().

        Args:
            forecast_length (int): Number of periods of data to forecast ahead
            regressor (numpy.Array): additional regressor, not used
            just_point_forecast (bool): If True, return a pandas.DataFrame of just point forecasts

        Returns:
            Either a PredictionObject of forecasts and metadata, or
            if just_point_forecast == True, a dataframe of point forecasts
        """
        predictStartTime = datetime.datetime.now()
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        test_index = self.create_forecast_index(forecast_length=forecast_length)
        if self.regression_type == 'Holiday':
            future_regressor = holiday_flag(
                test_index, country=self.holiday_country
            ).values
        if self.regression_type is not None:
            assert (
                len(future_regressor) == forecast_length
            ), "regressor not equal to forecast length"
            future_regressor = np.array(future_regressor)

        parallel = True
        alpha = 1 - self.prediction_interval
        args = {
            'freq': self.frequency,
            'regressor_train': self.regressor_train,
            'alpha': alpha,
            'level': self.level,
            'forecast_length': forecast_length,
            'regression_type': self.regression_type,
            'verbose_bool': False,
            'exog': future_regressor,
            'maxiter': self.maxiter,
            'cov_type': self.cov_type,
            'method': self.method,
            'autoregressive': self.autoregressive,
            'model_kwargs': self.model_kwargs,
        }

        def uc_forecast_by_column(current_series, args):
            """Run one series of Unobserved Components and return prediction."""
            series_name = current_series.name
            with warnings.catch_warnings():
                if not args['verbose_bool']:
                    warnings.simplefilter("ignore")
                if args['regression_type'] in ["User", "Holiday"]:
                    maModel = UnobservedComponents(
                        current_series,
                        freq=args['freq'],
                        exog=args['regressor_train'],
                        level=args['level'],
                        autoregressive=args['autoregressive'],
                        **args['model_kwargs'],
                    ).fit(
                        disp=args['verbose_bool'],
                        maxiter=args['maxiter'],
                        cov_type=args['cov_type'],
                        method=args['method'],
                    )
                else:
                    maModel = UnobservedComponents(
                        current_series,
                        freq=args['freq'],
                        level=args['level'],
                        # trend=args['trend'],
                        # cycle=args['cycle'],
                        # damped_cycle=args['damped_cycle'],
                        # irregular=args['irregular'],
                        autoregressive=args['autoregressive'],
                        **args['model_kwargs'],
                        # stochastic_cycle=args['stochastic_cycle'],
                        # stochastic_level=args['stochastic_level'],
                        # stochastic_trend=args['stochastic_trend'],
                    ).fit(
                        disp=args['verbose_bool'],
                        maxiter=args['maxiter'],
                        cov_type=args['cov_type'],
                        method=args['method'],
                    )
                series_len = current_series.shape[0]
                if args['regression_type'] in ["User", "Holiday"]:
                    outer_forecasts = maModel.get_prediction(
                        start=series_len,
                        end=series_len + args['forecast_length'] - 1,
                        exog=args['exog'],
                    )
                else:
                    outer_forecasts = maModel.get_forecast(args['forecast_length'])
                outer_forecasts_df = outer_forecasts.conf_int(alpha=args['alpha'])
            cforecast = outer_forecasts.summary_frame()['mean']
            clower_forecast = outer_forecasts_df.iloc[:, 0]
            cupper_forecast = outer_forecasts_df.iloc[:, 1]
            cforecast.name = series_name
            clower_forecast.name = series_name
            cupper_forecast.name = series_name
            return (cforecast, clower_forecast, cupper_forecast)

        parallel = True
        cols = self.df_train.columns.tolist()
        if self.n_jobs in [0, 1] or len(cols) < 4:
            parallel = False
        elif not joblib_present:
            parallel = False
        # joblib multiprocessing to loop through series
        if parallel:
            verbs = 0 if self.verbose < 1 else self.verbose - 1
            # dynamic timeout: minimum 300s, budget of 120s per series divided by n_jobs
            timeout_value = max(300, int(120 * len(cols) / self.n_jobs))
            df_list = Parallel(
                n_jobs=self.n_jobs, verbose=(verbs), timeout=timeout_value
            )(
                delayed(uc_forecast_by_column)(
                    current_series=self.df_train[col],
                    args=args,
                )
                for col in cols
            )
            complete = list(map(list, zip(*df_list)))
        else:
            df_list = []
            for col in cols:
                df_list.append(uc_forecast_by_column(self.df_train[col], args))
            complete = list(map(list, zip(*df_list)))
        forecast = pd.concat(complete[0], axis=1)
        lower_forecast = pd.concat(complete[1], axis=1)
        upper_forecast = pd.concat(complete[2], axis=1)

        if just_point_forecast:
            return forecast
        else:
            upper_forecast, lower_forecast = Point_to_Probability(
                self.df_train,
                forecast,
                method='historic_quantile',
                prediction_interval=self.prediction_interval,
            )

            predict_runtime = datetime.datetime.now() - predictStartTime
            prediction = PredictionObject(
                model_name=self.name,
                forecast_length=forecast_length,
                forecast_index=test_index,
                forecast_columns=forecast.columns,
                lower_forecast=lower_forecast,
                forecast=forecast,
                upper_forecast=upper_forecast,
                prediction_interval=self.prediction_interval,
                predict_runtime=predict_runtime,
                fit_runtime=self.fit_runtime,
                model_parameters=self.get_params(),
            )

            return prediction

    def get_new_params(self, method: str = 'random'):
        """Return dict of new parameters for parameter tuning."""
        levels = [
            'irregular',
            'fixed intercept',
            'deterministic constant',
            'local level',
            'random walk',
            'fixed slope',
            'deterministic trend',
            'local linear deterministic trend',
            'random walk with drift',
            'local linear trend',
            'smooth trend',
            'random trend',
        ]
        # Weighted selection - reduce probability of slow levels
        level_probabilities = [
            0.15,  # irregular - fast
            0.03,  # fixed intercept - can be slow
            0.1,  # deterministic constant - fast
            0.15,  # local level - fast
            0.15,  # random walk - fast
            0.05,  # fixed slope
            0.03,  # deterministic trend - can be slow
            0.05,  # local linear deterministic trend
            0.03,  # random walk with drift - can be slow
            0.08,  # local linear trend
            0.15,  # smooth trend - fast, good default
            0.03,  # random trend - can be slow
        ]
        level_choice = random.choices(levels, level_probabilities)[0]

        """
        level_choice = random.choice([True, False])
        if level_choice:
            trend_choice = random.choice([True, False])
        else:
            trend_choice = False
        cycle_choice = random.choice([True, False])
        if cycle_choice:
            damped_cycle_choice = random.choice([True, False])
        else:
            damped_cycle_choice = False
        irregular_choice = random.choice([True, False])
        stochastic_trend_choice = random.choice([True, False])
        stochastic_level_choice = random.choice([True, False])
        stochastic_cycle_choice = random.choice([True, False])
        """
        if "regressor" in method:
            regression_choice = "User"
        else:
            regression_list = [None, 'User', 'Holiday']
            regression_probability = [0.6, 0.2, 0.2]
            regression_choice = random.choices(regression_list, regression_probability)[
                0
            ]

        # Reduce maxiter for slow methods and slow levels
        maxiter_choice = random.choices([50, 100, 250], [0.5, 0.3, 0.2])[0]
        method_choice = random.choices(
            ["lbfgs", "bfgs", "powell", "cg", "newton", "nm"],
            [0.8, 0.1, 0.05, 0.05, 0.0, 0.0],  # Removed newton, reduced powell
        )[0]
        cov_type_choice = random.choices(
            ["opg", "oim", "approx", 'robust'],
            [0.85, 0.0, 0.08, 0.02],  # Reduced robust probability
        )[0]

        # If slow level, method, or cov_type, reduce maxiter
        slow_levels = [
            'fixed intercept',
            'deterministic trend',
            'random walk with drift',
            'random trend',
            'local linear deterministic trend',
        ]
        if (
            level_choice in slow_levels
            or method_choice in ['powell', 'newton', 'nm', 'bfgs']
            or cov_type_choice == 'robust'
        ):
            maxiter_choice = random.choice([50, 100])  # Cap at 100 for slow configs

        # Reduce autoregressive with already slow configs
        if level_choice in slow_levels or maxiter_choice == 250:
            ar_choice = random.choices([None, 1], [0.95, 0.05])[
                0
            ]  # Avoid AR with slow configs
        else:
            ar_choice = random.choices([None, 1, 2], [0.8, 0.1, 0.005])[0]

        return {
            'level': level_choice,
            'maxiter': maxiter_choice,
            'cov_type': cov_type_choice,
            'method': method_choice,
            # AR1 is helpful but AR2 is getting slow
            'autoregressive': ar_choice,
            'regression_type': regression_choice,
        }

    def get_params(self):
        """Return dict of current parameters."""
        return {
            'level': self.level,
            'maxiter': self.maxiter,
            'cov_type': self.cov_type,
            'method': self.method,
            'autoregressive': self.autoregressive,
            'regression_type': self.regression_type,
        }


class DynamicFactor(ModelObject):
    """DynamicFactor from Statsmodels

    Args:
        name (str): String to identify class
        frequency (str): String alias of datetime index frequency or else 'infer'
        prediction_interval (float): Confidence interval for probabilistic forecast

        regression_type (str): type of regression (None, 'User', or 'Holiday')

    """

    def __init__(
        self,
        name: str = "DynamicFactor",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        regression_type: str = None,
        holiday_country: str = 'US',
        random_seed: int = 2020,
        verbose: int = 0,
        k_factors: int = 1,
        factor_order: int = 0,
        **kwargs,
    ):
        ModelObject.__init__(
            self,
            name,
            frequency,
            prediction_interval,
            regression_type=regression_type,
            holiday_country=holiday_country,
            random_seed=random_seed,
            verbose=verbose,
        )
        self.k_factors = k_factors
        self.factor_order = factor_order

    def fit(self, df, future_regressor=None):
        """Train algorithm given data supplied.

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """
        df = self.basic_profile(df)
        if self.verbose > 1:
            self.verbose = True
        else:
            self.verbose = False
        self.df_train = df

        if self.regression_type == 'Holiday':
            self.regressor_train = holiday_flag(
                df.index, country=self.holiday_country
            ).values
        else:
            if self.regression_type is not None:
                if future_regressor is None:
                    raise ValueError(
                        "regression_type='User' but future_regressor not passed"
                    )
                else:
                    self.regressor_train = future_regressor

        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def predict(
        self, forecast_length: int, future_regressor=None, just_point_forecast=False
    ):
        """Generates forecast data immediately following dates of index supplied to .fit()

        Args:
            forecast_length (int): Number of periods of data to forecast ahead
            regressor (numpy.Array): additional regressor
            just_point_forecast (bool): If True, return a pandas.DataFrame of just point forecasts

        Returns:
            Either a PredictionObject of forecasts and metadata, or
            if just_point_forecast == True, a dataframe of point forecasts

         maModel = DynamicFactor(df_train, freq = 'MS', k_factors = 2, factor_order=2).fit()
         maPred = maModel.predict()
        """
        predictStartTime = datetime.datetime.now()
        from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor

        test_index = self.create_forecast_index(forecast_length=forecast_length)
        if self.regression_type == 'Holiday':
            future_regressor = holiday_flag(
                test_index, country=self.holiday_country
            ).values
        if self.regression_type is not None:
            assert (
                len(future_regressor) == forecast_length
            ), "regressor not equal to forecast length"

        if self.regression_type in ["User", "Holiday", 'user']:
            maModel = DynamicFactor(
                self.df_train,
                freq=self.frequency,
                exog=self.regressor_train,
                k_factors=self.k_factors,
                factor_order=self.factor_order,
            ).fit(disp=self.verbose, maxiter=100)

            exog = np.asarray(future_regressor)
            if exog.ndim == 1:
                exog = exog.reshape(-1, 1)
            forecast = maModel.predict(
                start=test_index[0], end=test_index[-1], exog=exog
            )
        else:
            maModel = DynamicFactor(
                self.df_train,
                freq=self.frequency,
                k_factors=self.k_factors,
                factor_order=self.factor_order,
            ).fit(disp=self.verbose, maxiter=100)
            forecast = maModel.predict(start=test_index[0], end=test_index[-1])

        if just_point_forecast:
            return forecast
        else:
            # outer forecasts
            alpha = 1 - self.prediction_interval
            # predict_results = maModel.get_prediction(start='2020',end='2021')
            if self.regression_type in ["User", "Holiday", 'user']:
                outer_forecasts = maModel.get_forecast(steps=forecast_length, exog=exog)
            else:
                outer_forecasts = maModel.get_forecast(steps=forecast_length)
            outer_forecasts_df = outer_forecasts.conf_int(alpha=alpha)
            df_size = int(outer_forecasts_df.shape[1] / 2)
            lower_df = outer_forecasts_df.iloc[:, 0:df_size]
            lower_df = lower_df.rename(columns=lambda x: x[6:])
            upper_df = outer_forecasts_df.iloc[:, df_size:]
            upper_df = upper_df.rename(columns=lambda x: x[6:])

            predict_runtime = datetime.datetime.now() - predictStartTime
            prediction = PredictionObject(
                model_name=self.name,
                forecast_length=forecast_length,
                forecast_index=test_index,
                forecast_columns=forecast.columns,
                lower_forecast=lower_df,
                forecast=forecast,
                upper_forecast=upper_df,
                prediction_interval=self.prediction_interval,
                predict_runtime=predict_runtime,
                fit_runtime=self.fit_runtime,
                model_parameters=self.get_params(),
            )

            return prediction

    def get_new_params(self, method: str = 'random'):
        """Return dict of new parameters for parameter tuning."""
        if method == "fast":
            k_factors_choice = 1
            factor_order_choice = 0
        elif method == "deep":
            # deep is explicitly unbudgeted, so the expensive cells stay available
            k_factors_choice = random.choices([1, 2, 3, 10], [0.4, 0.2, 0.2, 0.1])[0]
            factor_order_choice = random.choices([0, 1, 2, 3], [0.4, 0.3, 0.2, 0.1])[0]
        else:
            k_factors_choice = random.choices([1, 2, 3], [0.5, 0.3, 0.2])[0]
            if k_factors_choice >= 3:
                # slow: (3, 3) is ~376s, the rest of the k=3 row stays under 220s
                factor_order_choice = random.choices([0, 1, 2], [0.4, 0.35, 0.25])[0]
            else:
                factor_order_choice = random.choices(
                    [0, 1, 2, 3], [0.4, 0.3, 0.2, 0.1]
                )[0]

        if "regressor" in method:
            regression_choice = "User"
        elif method == "fast":
            regression_choice = None
        else:
            regression_list = [None, 'User', 'Holiday']
            regression_probability = [0.8, 0.1, 0.1]
            regression_choice = random.choices(regression_list, regression_probability)[
                0
            ]

        parameter_dict = {
            'k_factors': k_factors_choice,
            'factor_order': factor_order_choice,
            'regression_type': regression_choice,
        }
        return parameter_dict

    def get_params(self):
        """Return dict of current parameters."""
        parameter_dict = {
            'k_factors': self.k_factors,
            'factor_order': self.factor_order,
            'regression_type': self.regression_type,
        }
        return parameter_dict


class VECM(ModelObject):
    """VECM from Statsmodels

    Args:
        name (str): String to identify class
        frequency (str): String alias of datetime index frequency or else 'infer'
        prediction_interval (float): Confidence interval for probabilistic forecast

        regression_type (str): type of regression (None, 'User', or 'Holiday')

    """

    def __init__(
        self,
        name: str = "VECM",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        regression_type: str = None,
        holiday_country: str = 'US',
        random_seed: int = 2020,
        verbose: int = 0,
        deterministic: str = 'n',
        k_ar_diff: int = 1,
        seasons: int = 0,
        coint_rank: int = 1,
        **kwargs,
    ):
        ModelObject.__init__(
            self,
            name,
            frequency,
            prediction_interval,
            regression_type=regression_type,
            holiday_country=holiday_country,
            random_seed=random_seed,
            verbose=verbose,
        )
        self.deterministic = deterministic
        self.k_ar_diff = k_ar_diff
        self.seasons = seasons
        self.coint_rank = coint_rank

    def fit(self, df, future_regressor=None):
        """Train algorithm given data supplied.

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """
        df = self.basic_profile(df)
        self.df_train = df

        type_str = str(self.regression_type).lower()
        if type_str == 'holiday':
            self.regressor_train = holiday_flag(df.index, country=self.holiday_country)
        elif type_str == "user":
            if future_regressor is None:
                raise ValueError(
                    "regression_type='User' but no future_regressor supplied"
                )
            else:
                self.regressor_train = future_regressor

        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def predict(
        self, forecast_length: int, future_regressor=None, just_point_forecast=False
    ):
        """Generates forecast data immediately following dates of index supplied to .fit()

        Args:
            forecast_length (int): Number of periods of data to forecast ahead
            regressor (numpy.Array): additional regressor, not used
            just_point_forecast (bool): If True, return a pandas.DataFrame of just point forecasts

        Returns:
            Either a PredictionObject of forecasts and metadata, or
            if just_point_forecast == True, a dataframe of point forecasts
        """
        predictStartTime = datetime.datetime.now()
        from statsmodels.tsa.vector_ar.vecm import VECM

        test_index = self.create_forecast_index(forecast_length=forecast_length)
        if self.regression_type == 'Holiday':
            future_regressor = holiday_flag(test_index, country=self.holiday_country)
        elif self.regression_type is not None:
            assert (
                future_regressor.shape[0] == forecast_length
            ), "regressor row count not equal to forecast length"

        # LinAlgError: SVD did not converge (occurs when NaN in train data)
        # NaN must be removed for some BLAS packages else they will kill the kernel
        if self.regression_type in ["User", "Holiday", 'user']:
            maModel = VECM(
                self.df_train.replace([np.inf, -np.inf], np.nan).fillna(0),
                freq=self.frequency,
                exog=np.nan_to_num(np.array(self.regressor_train)),
                deterministic=self.deterministic,
                k_ar_diff=self.k_ar_diff,
                coint_rank=self.coint_rank,
                seasons=self.seasons,
            ).fit()
            # don't ask me why it is exog_fc here and not exog like elsewhere
            forecast = maModel.predict(
                steps=forecast_length, exog_fc=np.nan_to_num(np.array(future_regressor))
            )
        else:
            maModel = VECM(
                self.df_train.replace([np.inf, -np.inf], np.nan).fillna(0),
                freq=self.frequency,
                deterministic=self.deterministic,
                k_ar_diff=self.k_ar_diff,
            ).fit()
            forecast = maModel.predict(steps=forecast_length)
        forecast = pd.DataFrame(forecast, index=test_index, columns=self.column_names)

        if just_point_forecast:
            return forecast
        else:
            upper_forecast, lower_forecast = Point_to_Probability(
                self.df_train,
                forecast,
                method='historic_quantile',
                prediction_interval=self.prediction_interval,
            )

            predict_runtime = datetime.datetime.now() - predictStartTime
            prediction = PredictionObject(
                model_name=self.name,
                forecast_length=forecast_length,
                forecast_index=test_index,
                forecast_columns=forecast.columns,
                lower_forecast=lower_forecast,
                forecast=forecast,
                upper_forecast=upper_forecast,
                prediction_interval=self.prediction_interval,
                predict_runtime=predict_runtime,
                fit_runtime=self.fit_runtime,
                model_parameters=self.get_params(),
            )

            return prediction

    def get_new_params(self, method: str = 'random'):
        """Return dict of new parameters for parameter tuning."""
        deterministic_choice = random.choices(
            ["n", "co", "ci", "lo", "li", "cili", "colo"],
            [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        )[0]
        k_ar_diff_choice = random.choices([0, 1, 2, 3], [0.1, 0.5, 0.2, 0.2])[0]

        if "regressor" in method:
            regression_choice = "User"
        else:
            regression_list = [None, 'User', 'Holiday']
            regression_probability = [0.8, 0.15, 0.05]
            regression_choice = random.choices(regression_list, regression_probability)[
                0
            ]

        return {
            'deterministic': deterministic_choice,
            'k_ar_diff': k_ar_diff_choice,
            'seasons': random.choices([0, 7, 12], [0.9, 0.1, 0.1])[0],
            'coint_rank': random.choices([1, 2, 3], [0.6, 0.2, 0.2])[0],
            'regression_type': regression_choice,
        }

    def get_params(self):
        """Return dict of current parameters."""
        parameter_dict = {
            'deterministic': self.deterministic,
            'k_ar_diff': self.k_ar_diff,
            'seasons': self.seasons,
            'coint_rank': self.coint_rank,
            'regression_type': self.regression_type,
        }
        return parameter_dict


class VARMAX(ModelObject):
    """VARMAX from Statsmodels

    Args:
        name (str): String to identify class
        frequency (str): String alias of datetime index frequency or else 'infer'
        prediction_interval (float): Confidence interval for probabilistic forecast

        regression_type (str): type of regression (None, 'User', or 'Holiday')
    """

    def __init__(
        self,
        name: str = "VARMAX",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        regression_type: str = None,
        holiday_country: str = 'US',
        random_seed: int = 2020,
        verbose: int = 0,
        order: tuple = (1, 0),
        trend: str = 'c',
        **kwargs,
    ):
        ModelObject.__init__(
            self,
            name,
            frequency,
            prediction_interval,
            regression_type=regression_type,
            holiday_country=holiday_country,
            random_seed=random_seed,
            verbose=verbose,
        )
        self.order = order
        self.trend = trend

    def fit(self, df, future_regressor=None):
        """Train algorithm given data supplied

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """
        df = self.basic_profile(df)

        self.df_train = df

        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def predict(
        self, forecast_length: int, future_regressor=None, just_point_forecast=False
    ):
        """Generate forecast data immediately following dates of index supplied to .fit().

        Args:
            forecast_length (int): Number of periods of data to forecast ahead
            regressor (numpy.Array): additional regressor, not used
            just_point_forecast (bool): If True, return a pandas.DataFrame of just point forecasts

        Returns:
            Either a PredictionObject of forecasts and metadata, or
            if just_point_forecast == True, a dataframe of point forecasts

        """
        predictStartTime = datetime.datetime.now()
        test_index = self.create_forecast_index(forecast_length=forecast_length)
        from statsmodels.tsa.statespace.varmax import VARMAX

        maModel = VARMAX(
            self.df_train, freq=self.frequency, order=self.order, trend=self.trend
        ).fit(disp=self.verbose_bool)
        forecast = maModel.predict(start=test_index[0], end=test_index[-1])
        if just_point_forecast:
            return forecast
        else:
            # outer forecasts
            alpha = 1 - self.prediction_interval
            # predict_results = maModel.get_prediction(start='2020',end='2021')
            outer_forecasts = maModel.get_forecast(steps=forecast_length)
            outer_forecasts_df = outer_forecasts.conf_int(alpha=alpha)
            df_size = int(outer_forecasts_df.shape[1] / 2)
            lower_df = outer_forecasts_df.iloc[:, 0:df_size]
            lower_df = lower_df.rename(columns=lambda x: x[6:])
            upper_df = outer_forecasts_df.iloc[:, df_size:]
            upper_df = upper_df.rename(columns=lambda x: x[6:])

            predict_runtime = datetime.datetime.now() - predictStartTime
            prediction = PredictionObject(
                model_name=self.name,
                forecast_length=forecast_length,
                forecast_index=test_index,
                forecast_columns=forecast.columns,
                lower_forecast=lower_df,
                forecast=forecast,
                upper_forecast=upper_df,
                prediction_interval=self.prediction_interval,
                predict_runtime=predict_runtime,
                fit_runtime=self.fit_runtime,
                model_parameters=self.get_params(),
            )

            return prediction

    def get_new_params(self, method: str = 'random'):
        """Return dict of new parameters for parameter tuning."""
        # make these big and it's REAL slow, and if both p and q are non zero
        ar_choice = random.choices(
            [0, 1, 2, 5, 7, 10], [0.5, 0.5, 0.2, 0.01, 0.01, 0.001]
        )[0]
        if ar_choice == 0 or "deep" in method:
            ma_choice = random.choices([1, 2, 5, 7, 10], [0.8, 0.2, 0.01, 0.01, 0.001])[
                0
            ]
        else:
            ma_choice = 0
        trend_choice = random.choices(
            ['n', 'c', 't', 'ct', 'poly'], [0.2, 0.4, 0.1, 0.2, 0.1]
        )[0]
        if trend_choice == 'poly':
            trend_choice = [
                random.randint(0, 2),
                random.randint(0, 2),
                random.randint(0, 2),
                random.randint(0, 2),
            ]
        return {'order': (ar_choice, ma_choice), 'trend': trend_choice}

    def get_params(self):
        """Return dict of current parameters."""
        parameter_dict = {'order': self.order, 'trend': self.trend}
        return parameter_dict


class VAR(ModelObject):
    """VAR from Statsmodels.

    Args:
        name (str): String to identify class
        frequency (str): String alias of datetime index frequency or else 'infer'
        prediction_interval (float): Confidence interval for probabilistic forecast

        regression_type (str): type of regression (None, 'User', or 'Holiday')
    """

    def __init__(
        self,
        name: str = "VAR",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        regression_type: str = None,
        holiday_country: str = 'US',
        random_seed: int = 2020,
        verbose: int = 0,
        maxlags: int = 15,
        ic: str = 'fpe',
        **kwargs,
    ):
        ModelObject.__init__(
            self,
            name,
            frequency,
            prediction_interval,
            regression_type=regression_type,
            holiday_country=holiday_country,
            random_seed=random_seed,
            verbose=verbose,
        )
        self.maxlags = maxlags
        self.ic = ic

    def fit(self, df, future_regressor=None):
        """Train algorithm given data supplied.

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """
        df = self.basic_profile(df)
        self.df_train = df

        if self.regression_type == 'Holiday':
            self.regressor_train = holiday_flag(
                df.index, country=self.holiday_country
            ).values
        else:
            if self.regression_type is not None:
                if (np.array(future_regressor).shape[0]) != (df.shape[0]):
                    self.regression_type = None
                else:
                    self.regressor_train = future_regressor

        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def predict(
        self, forecast_length: int, future_regressor=None, just_point_forecast=False
    ):
        """Generates forecast data immediately following dates of index supplied to .fit()

        Args:
            forecast_length (int): Number of periods of data to forecast ahead
            regressor (numpy.Array): additional regressor, not used
            just_point_forecast (bool): If True, return a pandas.DataFrame of just point forecasts

        Returns:
            Either a PredictionObject of forecasts and metadata, or
            if just_point_forecast == True, a dataframe of point forecasts
        """
        predictStartTime = datetime.datetime.now()
        from statsmodels.tsa.api import VAR

        test_index = self.create_forecast_index(forecast_length=forecast_length)
        if self.regression_type == 'Holiday':
            future_regressor = holiday_flag(
                test_index, country=self.holiday_country
            ).values
        if self.regression_type is not None:
            assert (
                len(future_regressor) == forecast_length
            ), "regressor not equal to forecast length"
        if (self.df_train < 0).any(axis=None):
            from autots.tools.transform import PositiveShift

            transformer = PositiveShift(center_one=True)
            self.df_train = transformer.fit_transform(self.df_train)
        else:
            from autots.tools.transform import EmptyTransformer

            transformer = EmptyTransformer()

        # ic selection can pick 0 lags (select_order allows p=0), but statsmodels cannot
        # forecast a VAR(0) (forecast_interval IndexErrors), so k_ar<1 refits at lag 1.
        if self.regression_type in ["User", "Holiday"]:
            self.model = VAR(
                self.df_train, freq=self.frequency, exog=self.regressor_train
            ).fit(maxlags=self.maxlags, ic=self.ic, trend='n')
            if self.model.k_ar < 1:
                self.model = VAR(
                    self.df_train, freq=self.frequency, exog=self.regressor_train
                ).fit(maxlags=1, trend='n')
            forecast, lower_forecast, upper_forecast = self.model.forecast_interval(
                steps=len(test_index),
                exog_future=future_regressor,
                y=self.df_train.values,
            )
        else:
            self.model = VAR(self.df_train, freq=self.frequency).fit(
                ic=self.ic, maxlags=self.maxlags
            )
            if self.model.k_ar < 1:
                self.model = VAR(self.df_train, freq=self.frequency).fit(maxlags=1)
            forecast, lower_forecast, upper_forecast = self.model.forecast_interval(
                steps=len(test_index),
                y=self.df_train.values,
                alpha=1 - self.prediction_interval,
            )
        forecast = pd.DataFrame(forecast)
        forecast.index = test_index
        forecast.columns = self.column_names
        forecast = transformer.inverse_transform(forecast)
        lower_forecast = pd.DataFrame(lower_forecast)
        lower_forecast.index = test_index
        lower_forecast.columns = self.column_names
        lower_forecast = transformer.inverse_transform(lower_forecast)
        upper_forecast = pd.DataFrame(upper_forecast)
        upper_forecast.index = test_index
        upper_forecast.columns = self.column_names
        upper_forecast = transformer.inverse_transform(upper_forecast)

        if just_point_forecast:
            return forecast
        else:
            predict_runtime = datetime.datetime.now() - predictStartTime
            prediction = PredictionObject(
                model_name=self.name,
                forecast_length=forecast_length,
                forecast_index=test_index,
                forecast_columns=forecast.columns,
                lower_forecast=lower_forecast,
                forecast=forecast,
                upper_forecast=upper_forecast,
                prediction_interval=self.prediction_interval,
                predict_runtime=predict_runtime,
                fit_runtime=self.fit_runtime,
                model_parameters=self.get_params(),
            )

            return prediction

    def get_new_params(self, method: str = 'random'):
        """Return dict of new parameters for parameter tuning."""
        if "regressor" in method:
            regression_choice = "User"
        else:
            regression_list = [None, 'User', 'Holiday']
            regression_probability = [0.9, 0.05, 0.05]
            regression_choice = np.random.choice(
                a=regression_list, size=1, p=regression_probability
            ).item()
        maxlags_choice = np.random.choice([None, 5, 15], size=1).item()
        ic_choice = np.random.choice(['fpe', 'aic', 'bic', 'hqic'], size=1).item()

        parameter_dict = {
            'regression_type': regression_choice,
            'maxlags': maxlags_choice,
            'ic': ic_choice,
        }
        return parameter_dict

    def get_params(self):
        """Return dict of current parameters."""
        parameter_dict = {
            'regression_type': self.regression_type,
            'maxlags': self.maxlags,
            'ic': self.ic,
        }
        return parameter_dict


def theta_residual_variance(y, alpha):
    """Residual variance of the ARIMA(0,1,1)-with-drift the Theta method is equivalent
    to (MA coefficient alpha - 1), by conditional sum of squares on the differenced series.

    Replaces statsmodels' lazy SARIMAX MLE fit for the same quantity.
    """
    from scipy.signal import lfilter

    differenced = np.diff(np.asarray(y, dtype=float))
    differenced = differenced[np.isfinite(differenced)]
    if differenced.size < 2:
        return np.nan
    moving_average_coefficient = float(alpha) - 1.0
    # e_t = (dy_t - c) - ma * e_{t-1}
    residuals = lfilter(
        [1.0], [1.0, moving_average_coefficient], differenced - differenced.mean()
    )
    return float(np.mean(residuals**2))


class Theta(ModelObject):
    """Theta Model from Statsmodels

    Args:
        name (str): String to identify class
        frequency (str): String alias of datetime index frequency or else 'infer'
        prediction_interval (float): Confidence interval for probabilistic forecast
        params from Theta Model as per statsmodels

    """

    def __init__(
        self,
        name: str = "Theta",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        deseasonalize: bool = True,
        use_test: bool = True,
        difference: bool = False,
        period: int = None,
        theta: float = 2,
        use_mle: bool = False,
        method: str = "auto",
        holiday_country: str = 'US',
        random_seed: int = 2020,
        verbose: int = 0,
        n_jobs: int = None,
        **kwargs,
    ):
        ModelObject.__init__(
            self,
            name,
            frequency,
            prediction_interval,
            holiday_country=holiday_country,
            random_seed=random_seed,
            verbose=verbose,
            n_jobs=n_jobs,
        )
        self.deseasonalize = deseasonalize
        self.difference = difference
        self.use_test = use_test
        self.period = period
        self.method = method
        self.theta = theta
        self.use_mle = use_mle

    def fit(self, df, future_regressor=None):
        """Train algorithm given data supplied

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """
        df = self.basic_profile(df)

        self.df_train = df
        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def predict(
        self, forecast_length: int, future_regressor=None, just_point_forecast=False
    ):
        """Generates forecast data immediately following dates of index supplied to .fit()

        Args:
            forecast_length (int): Number of periods of data to forecast ahead
            regressor (numpy.Array): additional regressor, not used
            just_point_forecast (bool): If True, return a pandas.DataFrame of just point forecasts

        Returns:
            Either a PredictionObject of forecasts and metadata, or
            if just_point_forecast == True, a dataframe of point forecasts
        """
        predictStartTime = datetime.datetime.now()
        from statsmodels.tsa.forecasting.theta import ThetaModel

        test_index = self.create_forecast_index(forecast_length=forecast_length)
        args = {
            'deseasonalize': self.deseasonalize,
            'difference': self.difference,
            'use_test': self.use_test,
            'method': self.method,
            'period': self.period,
            'forecast_length': forecast_length,
            'prediction_interval': self.prediction_interval,
            'theta': self.theta,
            'use_mle': self.use_mle,
            'verbose': self.verbose,
        }

        def theta_forecast_by_column(current_series, args):
            """Run one series of Theta and return prediction."""
            series_name = current_series.name
            esModel = ThetaModel(
                current_series,
                deseasonalize=args['deseasonalize'],
                difference=args['difference'],
                use_test=args['use_test'],
                method=args['method'],
                period=args['period'],
            )
            # seasonal_decompose needs two full cycles; fit it as non-seasonal instead of raising.
            if (
                esModel.deseasonalize
                and esModel.period is not None
                and esModel.period > 1
                and current_series.shape[0] < 2 * esModel.period
            ):
                esModel = ThetaModel(
                    current_series,
                    deseasonalize=False,
                    difference=args['difference'],
                    use_test=False,
                    method=args['method'],
                    period=args['period'],
                )
            with warnings.catch_warnings():
                # warnings.simplefilter("ignore", category='ConvergenceWarning')
                if args['verbose'] < 2:
                    warnings.simplefilter("ignore")
                # fit model
                modelResult = esModel.fit(use_mle=args['use_mle'])
                # statsmodels otherwise fits a SARIMAX by MLE just for sigma2; its
                # Hessian can come out inf and numpy's SVD then never returns (no
                # signal can interrupt it), and the MLE per series is the slow part.
                if getattr(modelResult, "_sigma2", 0) is None:
                    deseasonalized = getattr(esModel, "_y", None)
                    if deseasonalized is not None:
                        modelResult._sigma2 = theta_residual_variance(
                            deseasonalized, modelResult.params.iloc[1]
                        )
                # generate forecasts
                esPred = modelResult.forecast(
                    steps=args['forecast_length'], theta=args['theta']
                )
                bound_predict = modelResult.prediction_intervals(
                    steps=args['forecast_length'],
                    theta=args['theta'],
                    alpha=(1 - args['prediction_interval']),
                )
                # overly clever identification of which is lower and upper
                sumz = bound_predict.sum()
                lower_forecast = bound_predict[sumz.idxmin()]
                upper_forecast = bound_predict[sumz.idxmax()]
            esPred = pd.Series(esPred)
            esPred.name = series_name
            lower_forecast.name = series_name
            upper_forecast.name = series_name
            return (esPred, lower_forecast, upper_forecast)

        parallel = True
        cols = self.df_train.columns.tolist()
        if self.n_jobs in [0, 1] or len(cols) < 5:
            parallel = False
        elif not joblib_present:
            parallel = False
        # joblib multiprocessing to loop through series
        if parallel:
            verbs = 0 if self.verbose < 1 else self.verbose - 1
            # dynamic timeout: minimum 300s, budget of 120s per series divided by n_jobs
            timeout_value = max(300, int(160 * len(cols) / self.n_jobs))
            df_list = Parallel(
                n_jobs=self.n_jobs, verbose=(verbs), timeout=timeout_value
            )(
                delayed(theta_forecast_by_column)(
                    current_series=self.df_train[col], args=args
                )
                for col in cols
            )
            complete = list(map(list, zip(*df_list)))
        else:
            df_list = []
            for col in cols:
                df_list.append(theta_forecast_by_column(self.df_train[col], args))
            complete = list(map(list, zip(*df_list)))
        forecast = pd.concat(complete[0], axis=1)
        lower_forecast = pd.concat(complete[1], axis=1)
        upper_forecast = pd.concat(complete[2], axis=1)
        forecast.index = test_index
        lower_forecast.index = test_index
        upper_forecast.index = test_index

        if just_point_forecast:
            return forecast
        else:
            predict_runtime = datetime.datetime.now() - predictStartTime
            prediction = PredictionObject(
                model_name=self.name,
                forecast_length=forecast_length,
                forecast_index=test_index,
                forecast_columns=forecast.columns,
                lower_forecast=lower_forecast,
                forecast=forecast,
                upper_forecast=upper_forecast,
                prediction_interval=self.prediction_interval,
                predict_runtime=predict_runtime,
                fit_runtime=self.fit_runtime,
                model_parameters=self.get_params(),
            )

            return prediction

    def get_new_params(self, method: str = 'random'):
        """Return dict of new parameters for parameter tuning."""
        if method in ["deep"]:
            period = random.choices([None, 7, 28, 288], [0.8, 0.1, 0.1, 0.01])[0]
        else:
            period = None
        return {
            'deseasonalize': random.choices([True, False], [0.8, 0.2])[0],
            'difference': random.choice([True, False]),
            'use_test': random.choices([True, False], [0.4, 0.2])[0],
            'method': "auto",
            'period': period,
            'theta': random.choices(
                [1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 2.0, 2.5, 3.0, 4.0],
                [0.1, 0.1, 0.2, 0.1, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
            )[0],
            'use_mle': random.choices([True, False], [0.0001, 0.99])[0],
        }

    def get_params(self):
        """Return dict of current parameters."""
        return {
            'deseasonalize': self.deseasonalize,
            'difference': self.difference,
            'use_test': self.use_test,
            'method': self.method,
            'period': self.period,
            'theta': self.theta,
            'use_mle': self.use_mle,
        }


class ARDL(ModelObject):
    """ARDL from Statsmodels.

    Args:
        name (str): String to identify class
        frequency (str): String alias of datetime index frequency or else 'infer'
        prediction_interval (float): Confidence interval for probabilistic forecast
        lags (int): lags 1 to max
        trend (str): n/c/t/ct
        order (int): 0 to max
        regression_type (str or list): type of regression (None, 'User', 'Holiday', or a datepart method).
            Can also be a list to combine multiple regression types, e.g., ['common_fourier_rw', 'holiday']
        n_jobs (int): passed to joblib for multiprocessing. Set to none for context manager.

    """

    def __init__(
        self,
        name: str = "ARDL",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        lags: int = 1,
        trend: str = "c",
        order: int = 0,
        causal: bool = False,
        regression_type: str = "holiday",
        holiday_country: str = 'US',
        random_seed: int = 2020,
        verbose: int = 0,
        n_jobs: int = None,
        **kwargs,
    ):
        ModelObject.__init__(
            self,
            name,
            frequency,
            prediction_interval,
            regression_type=regression_type,
            holiday_country=holiday_country,
            random_seed=random_seed,
            verbose=verbose,
            n_jobs=n_jobs,
        )
        self.lags = lags
        self.trend = trend
        self.order = order
        self.causal = causal

    def fit(self, df, future_regressor=None):
        """Train algorithm given data supplied .

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """
        df = self.basic_profile(df)
        self.regressor_train = None

        # Handle list of regression types
        if isinstance(self.regression_type, list):
            regressor_parts = []
            for reg_type in self.regression_type:
                if reg_type == 'holiday':
                    regressor_parts.append(
                        pd.DataFrame(
                            holiday_flag(df.index, country=self.holiday_country)
                        )
                    )
                elif reg_type in date_part_methods:
                    regressor_parts.append(date_part(df.index, method=reg_type))
                elif reg_type in ["User", "user"]:
                    if future_regressor is None:
                        raise ValueError(
                            "regression_type='User' but future_regressor not supplied"
                        )
                    else:
                        regressor_parts.append(future_regressor.reindex(df.index))
                elif reg_type not in [None, 'None']:
                    raise ValueError(
                        f"ARDL regression_type `{reg_type}` not recognized"
                    )
            if regressor_parts:
                self.regressor_train = pd.concat(regressor_parts, axis=1)
        elif self.regression_type == 'holiday':
            self.regressor_train = pd.DataFrame(
                holiday_flag(df.index, country=self.holiday_country)
            )
        elif self.regression_type in date_part_methods:
            self.regressor_train = date_part(df.index, method=self.regression_type)
        elif self.regression_type in ["User", "user"]:
            if future_regressor is None:
                raise ValueError(
                    "regression_type='User' but future_regressor not supplied"
                )
            else:
                self.regressor_train = future_regressor.reindex(df.index)
        elif self.regression_type in [None, 'None']:
            pass
        else:
            raise ValueError(
                f"ARDL regression_type `{self.regression_type}` not recognized"
            )
        self.df_train = df

        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def predict(
        self, forecast_length: int, future_regressor=None, just_point_forecast=False
    ):
        """Generate forecast data immediately following dates of index supplied to .fit().

        Args:
            forecast_length (int): Number of periods of data to forecast ahead
            regressor (numpy.Array): additional regressor, not used
            just_point_forecast (bool): If True, return a pandas.DataFrame of just point forecasts

        Returns:
            Either a PredictionObject of forecasts and metadata, or
            if just_point_forecast == True, a dataframe of point forecasts
        """
        predictStartTime = datetime.datetime.now()
        from statsmodels.tsa.api import ARDL

        def ardl_per_column(current_series, args):
            with warnings.catch_warnings():
                try:
                    if args['verbose'] < 2:
                        warnings.simplefilter("ignore", category=UserWarning)
                        # warnings.simplefilter("ignore", category='ConvergenceWarning')
                    if args['regression_type'] not in [None, 'None']:
                        maModel = ARDL(
                            current_series,
                            lags=args['lags'],
                            trend=args['trend'],
                            order=args['order'],
                            exog=args['regressor_train'],
                            causal=args['causal'],
                        ).fit()
                    else:
                        maModel = ARDL(
                            current_series,
                            lags=args['lags'],
                            trend=args['trend'],
                            order=args['order'],
                            causal=args['causal'],
                        ).fit()
                    series_len = current_series.shape[0]
                    if args['regression_type'] not in [None, 'None']:
                        outer_forecasts = maModel.get_prediction(
                            start=series_len,
                            end=series_len + args['forecast_length'] - 1,
                            exog_oos=args['exog'],
                        )
                    else:
                        outer_forecasts = maModel.get_prediction(
                            start=series_len,
                            end=series_len + args['forecast_length'] - 1,
                        )
                    outer_forecasts_df = outer_forecasts.conf_int(alpha=args['alpha'])
                    cforecast = outer_forecasts.summary_frame()['mean']
                    clower_forecast = outer_forecasts_df.iloc[:, 0]
                    cupper_forecast = outer_forecasts_df.iloc[:, 1]
                except Exception as e:
                    raise ValueError(
                        f"ARDL series {current_series.name} failed with error {repr(e)} exog train {args['regressor_train']} and predict {args['exog']}"
                    ) from e
            cforecast.name = current_series.name
            clower_forecast.name = current_series.name
            cupper_forecast.name = current_series.name
            return (cforecast, clower_forecast, cupper_forecast)

        test_index = self.create_forecast_index(forecast_length=forecast_length)
        alpha = 1 - self.prediction_interval

        # Handle list of regression types
        if isinstance(self.regression_type, list):
            regressor_parts = []
            for reg_type in self.regression_type:
                if reg_type == 'holiday':
                    regressor_parts.append(
                        pd.DataFrame(
                            holiday_flag(test_index, country=self.holiday_country)
                        )
                    )
                elif reg_type in date_part_methods:
                    regressor_parts.append(date_part(test_index, method=reg_type))
                elif reg_type not in [None, 'None']:
                    # For User type in list, future_regressor should be passed in
                    pass
            if regressor_parts:
                future_regressor = pd.concat(regressor_parts, axis=1)
        elif self.regression_type == 'holiday':
            future_regressor = pd.DataFrame(
                holiday_flag(test_index, country=self.holiday_country)
            )
        elif self.regression_type in date_part_methods:
            future_regressor = date_part(test_index, method=self.regression_type)

        if self.regression_type is not None and not isinstance(
            self.regression_type, list
        ):
            assert (
                future_regressor.shape[0] == forecast_length
            ), "regressor not equal to forecast length"
        elif isinstance(self.regression_type, list) and len(self.regression_type) > 0:
            if self.regressor_train is not None:
                assert (
                    future_regressor.shape[0] == forecast_length
                ), "regressor not equal to forecast length"

        args = {
            'lags': self.lags,
            'order': self.order,
            'causal': self.causal,
            'regression_type': self.regression_type,
            'regressor_train': self.regressor_train,
            'exog': future_regressor,
            'trend': self.trend,
            'alpha': alpha,
            'forecast_length': forecast_length,
            'verbose': self.verbose,
        }
        parallel = True
        cols = self.df_train.columns.tolist()
        if self.n_jobs in [0, 1] or len(cols) < 4:
            parallel = False
        elif not joblib_present:
            parallel = False
        # joblib multiprocessing to loop through series
        if parallel:
            verbs = 0 if self.verbose < 1 else self.verbose - 1
            # dynamic timeout: minimum 300s, budget of 120s per series divided by n_jobs
            timeout_value = max(300, int(180 * len(cols) / self.n_jobs))
            df_list = Parallel(
                n_jobs=self.n_jobs, verbose=(verbs), timeout=timeout_value
            )(
                delayed(ardl_per_column)(
                    current_series=self.df_train[col],
                    args=args,
                )
                for col in cols
            )
            complete = list(map(list, zip(*df_list)))
        else:
            df_list = []
            for col in cols:
                df_list.append(ardl_per_column(self.df_train[col], args))
            complete = list(map(list, zip(*df_list)))
        forecast = pd.concat(complete[0], axis=1)
        lower_forecast = pd.concat(complete[1], axis=1)
        upper_forecast = pd.concat(complete[2], axis=1)

        if just_point_forecast:
            return forecast
        else:
            predict_runtime = datetime.datetime.now() - predictStartTime
            prediction = PredictionObject(
                model_name=self.name,
                forecast_length=forecast_length,
                forecast_index=test_index,
                forecast_columns=forecast.columns,
                lower_forecast=lower_forecast,
                forecast=forecast,
                upper_forecast=upper_forecast,
                prediction_interval=self.prediction_interval,
                predict_runtime=predict_runtime,
                fit_runtime=self.fit_runtime,
                model_parameters=self.get_params(),
            )

            return prediction

    def get_new_params(self, method: str = 'random'):
        """Return dict of new parameters for parameter tuning."""
        if "regressor" in method:
            regression_choice = "User"
        else:
            regression_list = [None, 'User', 'holiday', 'datepart', 'list']
            regression_probability = [0.1, 0.3, 0.2, 0.2, 0.2]
            regression_choice = random.choices(regression_list, regression_probability)[
                0
            ]
            if regression_choice == "datepart":
                regression_choice = random.choice(date_part_methods)
            elif regression_choice == 'list':
                # Create a list with 2-3 regression types
                list_options = ['holiday'] + date_part_methods
                n_types = random.choices([2, 3], [0.7, 0.3])[0]
                regression_choice = random.sample(
                    list_options, min(n_types, len(list_options))
                )
        if regression_choice is None:
            order_choice = 0
        else:
            order_choice = random.choices([0, 1, 2, 3, 4], [0.2, 0.5, 0.2, 0.1, 0.01])[
                0
            ]

        return {
            'lags': random.choices([1, 2, 3, 4, 7], [0.4, 0.3, 0.2, 0.1, 0.01])[0],
            'trend': random.choices(['n', 'c', 't', 'ct'], [0.1, 0.4, 0.1, 0.1])[0],
            'order': order_choice,
            'causal': random.choices([False, True], [0.9, 0.1])[0],
            'regression_type': regression_choice,
        }

    def get_params(self):
        """Return dict of current parameters."""
        return {
            'lags': self.lags,
            'trend': self.trend,
            'order': self.order,
            'causal': self.causal,
            'regression_type': self.regression_type,
        }


class DynamicFactorMQ(ModelObject):
    """DynamicFactorMQ from Statsmodels

    Args:
        name (str): String to identify class
        frequency (str): String alias of datetime index frequency or else 'infer'
        prediction_interval (float): Confidence interval for probabilistic forecast

    """

    def __init__(
        self,
        name: str = "DynamicFactorMQ",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        regression_type: str = None,
        holiday_country: str = 'US',
        random_seed: int = 2020,
        verbose: int = 0,
        factors: int = 1,
        factor_orders: int = 2,
        factor_multiplicities: int = None,
        idiosyncratic_ar1: bool = False,
        maxiter: int = 1000,
        **kwargs,
    ):
        ModelObject.__init__(
            self,
            name,
            frequency,
            prediction_interval,
            regression_type=regression_type,
            holiday_country=holiday_country,
            random_seed=random_seed,
            verbose=verbose,
        )
        self.factors = factors
        self.factor_orders = factor_orders
        self.factor_multiplicities = factor_multiplicities
        self.idiosyncratic_ar1 = idiosyncratic_ar1
        self.maxiter = maxiter

    def fit(self, df, future_regressor=None):
        """Train algorithm given data supplied.

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """
        df = self.basic_profile(df)
        if self.verbose > 2:
            self.verbose = True
        else:
            self.verbose = False
        self.df_train = df

        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def predict(
        self, forecast_length: int, future_regressor=None, just_point_forecast=False
    ):
        """Generates forecast data immediately following dates of index supplied to .fit()

        Args:
            forecast_length (int): Number of periods of data to forecast ahead
            regressor (numpy.Array): additional regressor
            just_point_forecast (bool): If True, return a pandas.DataFrame of just point forecasts

        Returns:
            Either a PredictionObject of forecasts and metadata, or
            if just_point_forecast == True, a dataframe of point forecasts
        """
        predictStartTime = datetime.datetime.now()
        from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

        test_index = self.create_forecast_index(forecast_length=forecast_length)

        maModel = DynamicFactorMQ(
            self.df_train,
            freq=self.frequency,
            factors=self.factors,
            factor_orders=self.factor_orders,
            factor_multiplicities=self.factor_multiplicities,
            idiosyncratic_ar1=self.idiosyncratic_ar1,
        ).fit(disp=self.verbose, maxiter=self.maxiter)
        forecast = maModel.predict(start=test_index[0], end=test_index[-1])

        if just_point_forecast:
            return forecast
        else:
            # outer forecasts
            alpha = 1 - self.prediction_interval
            # predict_results = maModel.get_prediction(start='2020',end='2021')
            outer_forecasts = maModel.get_forecast(steps=forecast_length)
            outer_forecasts_df = outer_forecasts.conf_int(alpha=alpha)
            df_size = int(outer_forecasts_df.shape[1] / 2)
            lower_df = outer_forecasts_df.iloc[:, 0:df_size]
            lower_df = lower_df.rename(columns=lambda x: x[6:])
            upper_df = outer_forecasts_df.iloc[:, df_size:]
            upper_df = upper_df.rename(columns=lambda x: x[6:])

            predict_runtime = datetime.datetime.now() - predictStartTime
            prediction = PredictionObject(
                model_name=self.name,
                forecast_length=forecast_length,
                forecast_index=test_index,
                forecast_columns=forecast.columns,
                lower_forecast=lower_df,
                forecast=forecast,
                upper_forecast=upper_df,
                prediction_interval=self.prediction_interval,
                predict_runtime=predict_runtime,
                fit_runtime=self.fit_runtime,
                model_parameters=self.get_params(),
            )

            return prediction

    def get_new_params(self, method: str = 'random'):
        """Return dict of new parameters for parameter tuning."""
        if method == "fast":
            k_factors_choice = random.choices([1, 2, 3], [0.5, 0.3, 0.2])[0]
        elif method == "deep":
            # deep is explicitly unbudgeted
            k_factors_choice = random.choices([1, 2, 3, 10], [0.4, 0.2, 0.2, 0.1])[0]
        else:
            k_factors_choice = random.choices([1, 2, 3, 10], [0.4, 0.2, 0.2, 0.05])[0]

        if method == "deep" or k_factors_choice == 1:
            factor_order_choice = random.choices([1, 2, 3, 4], [0.3, 0.2, 0.1, 0.02])[0]
            multiplicities_choice = random.choice([None, 2])
            ar1_choice = random.choice([True, False])
        else:
            # from factors=2 up these get expensive fast, so bias to the cheap values
            if method == "fast":
                factor_order_choice = 1
            else:
                factor_order_choice = random.choices(
                    [1, 2, 3, 4], [0.5, 0.15, 0.05, 0.01]
                )[0]
            multiplicities_choice = (
                # slow: multiplicities=2 at factors=10 is ~291s
                None
                if k_factors_choice >= 10
                else random.choices([None, 2], [0.8, 0.2])[0]
            )
            ar1_choice = random.choices([True, False], [0.8, 0.2])[0]

        parameter_dict = {
            'factors': k_factors_choice,
            'factor_orders': factor_order_choice,
            "factor_multiplicities": multiplicities_choice,
            'idiosyncratic_ar1': ar1_choice,
        }
        return parameter_dict

    def get_params(self):
        """Return dict of current parameters."""
        parameter_dict = {
            'factors': self.factors,
            'factor_orders': self.factor_orders,
            'factor_multiplicities': self.factor_multiplicities,
            'idiosyncratic_ar1': self.idiosyncratic_ar1,
        }
        return parameter_dict
