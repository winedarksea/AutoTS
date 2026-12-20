"""Preprocessing data methods."""

import copy
import random
import warnings
from collections.abc import Mapping
import numpy as np
import pandas as pd
from autots.tools.impute import FillNA, df_interpolate
from autots.tools.level_shift import (
    detect_multiscale,
    detect_multiscale_shared,
    tail_scan as level_shift_tail_scan,
)
from autots.tools.level_shift_seasonality import (
    deseasonalize as level_shift_deseasonalize,
)
from autots.tools.level_shift_selection import select_run_peaks
from autots.tools.level_shift_sizing import additive_shift, ratio_shift, size_breaks
from autots.tools.seasonal import (
    date_part,
    seasonal_int,
    random_datepart,
)
from autots.tools.changepoints import half_yr_spacing, ChangepointDetector
from autots.tools.cointegration import btcd_decompose
from autots.tools.constraint import (
    fit_constraint,
    apply_fit_constraint,
    constraint_new_params,
)
from autots.models.sklearn import (
    generate_regressor_params,
    retrieve_regressor,
    retrieve_classifier,
    generate_classifier_params,
)
from autots.models.base import PredictionObject
from autots.tools.anomaly_utils import (
    anomaly_new_params,
    anomaly_scores_to_strength,
    detect_anomalies,
    anomaly_df_to_holidays,
    holiday_new_params,
    dates_to_holidays,
    fit_anomaly_classifier,
    score_to_anomaly,
)
from autots.tools.window_functions import window_lin_reg_mean_no_nan, np_2d_arange
from autots.tools.fast_kalman import KalmanFilter
from autots.tools.fast_kalman_params import new_kalman_params
from autots.tools.shaping import infer_frequency
from autots.tools.holiday import holiday_flag
from autots.tools.holiday_anomaly import named_holiday_suppression_mask
from autots.tools.fft import FFT as fft_class
from autots.tools.percentile import nan_quantile
from autots.tools.fir_filter import (
    generate_random_fir_params,
    fft_fir_filter_to_timeseries,
)
from autots.tools.g7xx_codec import (
    G711Scaler,
    G726Filter,
)
from autots.tools.g7xx_codec import _mu_law_compress, _a_law_compress
from autots.tools.hierarchial import (
    ledoit_wolf_covariance,
    mint_reconcile,
    erm_reconcile,
    volatility_weighted_mint_reconcile,
    iterative_mint_reconcile,
    iterative_volatility_mint_reconcile,
)

try:
    from scipy.signal import butter, sosfiltfilt, savgol_filter
    from scipy.optimize import curve_fit
    from scipy.stats import norm
    from scipy.signal import fftconvolve
except Exception:
    from autots.tools.mocks import (
        norm,
        curve_fit,
        butter,
        sosfiltfilt,
        savgol_filter,
        fftconvolve,
    )

try:
    from statsmodels.tsa.filters.filtertools import convolution_filter
except Exception:
    from autots.tools.mocks import convolution_filter

from autots.tools.mocks import StandardScaler

try:
    from joblib import Parallel, delayed
except Exception:
    pass


class EmptyTransformer(object):
    """Base transformer returning raw data."""

    def __init__(self, name: str = "EmptyTransformer", **kwargs):
        self.name = name

    def _fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self._fit(df)
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self._fit(df)

    def __repr__(self):
        """Print."""
        return "Transformer " + str(self.name) + ", uses standard .fit/.transform"

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters"""
        if method == "test":
            return {"test": random.choice([1, 2])}
        else:
            return {}


def remove_outliers(df, std_threshold: float = 3):
    """Replace outliers with np.nan.
    https://stackoverflow.com/questions/23199796/detect-and-exclude-outliers-in-pandas-data-frame

    Args:
        df (pandas.DataFrame): DataFrame containing numeric data, DatetimeIndex
        std_threshold (float): The number of standard deviations away from mean to count as outlier.

    """

    df = df[np.abs(df - df.mean()) <= (std_threshold * df.std())]
    return df


def clip_outliers(df, std_threshold: float = 4):
    """Replace outliers above threshold with that threshold. Axis = 0.

    Args:
        df (pandas.DataFrame): DataFrame containing numeric data
        std_threshold (float): The number of standard deviations away from mean to count as outlier.
    """
    df_std = df.std(axis=0, skipna=True)
    df_mean = df.mean(axis=0, skipna=True)

    lower = df_mean - (df_std * std_threshold)
    upper = df_mean + (df_std * std_threshold)
    df2 = df.clip(lower=lower, upper=upper, axis=1)

    return df2


def simple_context_slicer(df, method: str = "None", forecast_length: int = 30):
    """Condensed version of context_slicer with more limited options.

    Args:
        df (pandas.DataFrame): training data frame to slice
        method (str): Option to slice dataframe

            - 'None' - return unaltered dataframe
            - 'HalfMax' - return half of dataframe
            - 'ForecastLength' - return dataframe equal to length of forecast
            - '2ForecastLength' - return dataframe equal to twice length of forecast
              (also takes 4, 6, 8, 10 in addition to 2)
            - 'n' - any integer length to slice by
            - '-n' - full length less this amount
            - "0.n" - this percent of the full data

    """
    if method in [None, "None"]:
        return df

    if not df.index.is_monotonic_increasing:
        df = df.sort_index(ascending=True)

    if "forecastlength" in str(method).lower():
        len_int = int([x for x in str(method) if x.isdigit()][0])
        return df.tail(len_int * forecast_length)
    elif method == "HalfMax":
        return df.tail(int(len(df.index) / 2))
    elif str(method).replace("-", "").replace(".", "").isdigit():
        method = float(method)
        if method >= 1:
            return df.tail(int(method))
        elif method > -1:
            return df.tail(int(df.shape[0] * abs(method)))
        else:
            return df.tail(int(df.shape[0] + method))
    else:
        raise ValueError(f"context_slicer method `{method}` not recognized")
        return df


class Detrend(EmptyTransformer):
    """Remove a linear trend from the data."""

    def __init__(
        self,
        model: str = "GLS",
        phi: float = 1.0,
        window: int = None,
        transform_dict=None,
        **kwargs,
    ):
        super().__init__(name="Detrend")
        self.model = model
        self.need_positive = ["Poisson", "Gamma", "Tweedie"]
        self.phi = phi
        self.window = window
        self.transform_dict = transform_dict

    @staticmethod
    def get_new_params(method: str = "random"):
        window = random.choices(
            [None, 365, 900, 30, 90, 10], [2.5, 0.05, 0.05, 0.15, 0.15, 0.1]
        )[0]
        if method == "fast":
            choice = random.choices(["GLS", "Linear"], [0.5, 0.5], k=1)[0]
            phi = random.choices([1, 0.999, 0.998, 0.99], [0.9, 0.05, 0.01, 0.01])[0]
        else:
            choice = random.choices(
                [
                    "GLS",
                    "Linear",
                    "Poisson",
                    "Tweedie",
                    "Gamma",
                ],
                [0.3, 0.4, 0.1, 0.1, 0.1],
                k=1,
            )[0]
            phi = random.choices([1, 0.999, 0.998, 0.99], [0.9, 0.1, 0.05, 0.05])[0]
        return {
            "model": choice,
            "phi": phi,
            "window": window,
            "transform_dict": random_cleaners(),
        }

    def _retrieve_detrend(self, detrend: str = "Linear", multioutput=True):
        if detrend == "Linear":
            from sklearn.linear_model import LinearRegression

            return LinearRegression(fit_intercept=True)
        elif detrend == "Poisson":
            from sklearn.linear_model import PoissonRegressor
            from sklearn.multioutput import MultiOutputRegressor

            return MultiOutputRegressor(
                PoissonRegressor(fit_intercept=True, max_iter=200)
            )
        elif detrend == "Tweedie":
            from sklearn.linear_model import TweedieRegressor
            from sklearn.multioutput import MultiOutputRegressor

            return MultiOutputRegressor(TweedieRegressor(power=1.5, max_iter=200))
        elif detrend == "Gamma":
            from sklearn.linear_model import GammaRegressor
            from sklearn.multioutput import MultiOutputRegressor

            return MultiOutputRegressor(
                GammaRegressor(fit_intercept=True, max_iter=200)
            )
        elif detrend == "TheilSen":
            from sklearn.linear_model import TheilSenRegressor
            from sklearn.multioutput import MultiOutputRegressor

            return MultiOutputRegressor(TheilSenRegressor())
        elif detrend == "RANSAC":
            from sklearn.linear_model import RANSACRegressor

            return RANSACRegressor()
        elif detrend == "ARD":
            from sklearn.linear_model import ARDRegression
            from sklearn.multioutput import MultiOutputRegressor

            return MultiOutputRegressor(ARDRegression())
        elif detrend == 'ElasticNet':
            if multioutput:
                from sklearn.linear_model import MultiTaskElasticNet

                regr = MultiTaskElasticNet(alpha=1.0)
            else:
                from sklearn.linear_model import ElasticNet

                regr = ElasticNet(alpha=1.0)
            return regr
        elif detrend == 'Ridge':
            from sklearn.linear_model import Ridge

            return Ridge()
        else:
            from sklearn.linear_model import LinearRegression

            return LinearRegression()

    def fit(self, df):
        """Fits trend for later detrending.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        try:
            df = df.astype(float)
        except Exception:
            raise ValueError("Data Cannot Be Converted to Numeric Float")

        # this is meant mostly for filling in some smoothing we don't want kept on original
        if self.transform_dict is not None:
            model = GeneralTransformer(**self.transform_dict)
            Y = model.fit_transform(df)
        else:
            Y = df.to_numpy()
        X = pd.to_numeric(df.index, errors="coerce", downcast="integer").to_numpy()
        if self.window is not None:
            Y = Y[-self.window :]
            X = X[-self.window :]
        if self.model == "GLS":
            from statsmodels.regression.linear_model import GLS

            self.trained_model = GLS(Y, X, missing="drop").fit()
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.trained_model = self._retrieve_detrend(
                    detrend=self.model, multioutput=df.shape[1] > 1
                )
                if self.model in self.need_positive:
                    self.trnd_trans = PositiveShift(
                        log=False, center_one=True, squared=False
                    )
                    Y = pd.DataFrame(self.trnd_trans.fit_transform(df)).to_numpy()
                    if self.window is not None:
                        Y = Y[-self.window :]
                X = X.reshape((-1, 1))
                self.trained_model.fit(X, Y)
        self.shape = df.shape
        return self

    def fit_transform(self, df):
        """Fit and Return Detrended DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)

    def transform(self, df):
        """Return detrended data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        try:
            df = df.astype(float)
        except Exception:
            raise ValueError("Data Cannot Be Converted to Numeric Float")
        X = pd.to_numeric(df.index, errors="coerce", downcast="integer").values
        if self.model != "GLS":
            X = X.reshape((-1, 1))
        # df = df.astype(float) - self.model.predict(X)
        # pd.Series([phi] * 10).pow(range(10))
        if self.model in self.need_positive:
            temp = pd.DataFrame(
                self.trained_model.predict(X), index=df.index, columns=df.columns
            )
            temp = self.trnd_trans.inverse_transform(temp)
            df = df - temp
        else:
            if self.model == "GLS" and df.shape[1] == 1:
                pred = self.trained_model.predict(X)
                pred = pred.reshape(-1, 1)
                df = df - pred
            else:
                df = df - self.trained_model.predict(X)
        return df

    def inverse_transform(self, df):
        """Return data to original form.
        Will only match original if phi==1

        Args:
            df (pandas.DataFrame): input dataframe
        """
        # try:
        #     df = df.astype(float)
        # except Exception:
        #     raise ValueError("Data Cannot Be Converted to Numeric Float")
        x_in = df.index
        if not isinstance(x_in, pd.DatetimeIndex):
            x_in = pd.DatetimeIndex(x_in)
        X = pd.to_numeric(x_in, errors="coerce", downcast="integer").values
        if self.model != "GLS":
            X = X.reshape((-1, 1))
        if self.model in self.need_positive:
            temp = self.trnd_trans.inverse_transform(
                pd.DataFrame(
                    self.trained_model.predict(X), index=x_in, columns=df.columns
                )
            )
            if self.phi != 1:
                temp = temp.mul(
                    pd.Series([self.phi] * df.shape[0], index=temp.index).pow(
                        range(df.shape[0])
                    ),
                    axis=0,
                )
            df = df + temp
        else:
            pred = pd.DataFrame(
                self.trained_model.predict(X), index=x_in, columns=df.columns
            )
            if self.phi != 1:
                pred = pred.mul(
                    pd.Series([self.phi] * df.shape[0], index=pred.index).pow(
                        range(df.shape[0])
                    ),
                    axis=0,
                )
            df = df + pred
        return df


class StatsmodelsFilter(EmptyTransformer):
    """Irreversible filters.
    Args:
        method (str): bkfilter or cffilter or convolution_filter
    """

    def __init__(self, method: str = "bkfilter", **kwargs):
        super().__init__(name="StatsmodelsFilter")
        self.method = method
        self.filters = {
            "bkfilter": self.bkfilter,
            "cffilter": self.cffilter,
            "convolution_filter": self.convolution_filter,
        }

    def fit_transform(self, df):
        """Fit and Return Detrended DataFrame.
        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self.transform(df)

    def transform(self, df):
        """Return detrended data.
        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self.filters[self.method](df)

    def bkfilter(self, df):
        from statsmodels.tsa.filters import bk_filter

        cycles = bk_filter.bkfilter(df, K=1)
        cycles.columns = df.columns
        return (df - cycles).ffill().bfill()

    def cffilter(self, df):
        from statsmodels.tsa.filters import cf_filter

        cycle, trend = cf_filter.cffilter(df)
        if isinstance(cycle, pd.Series):
            cycle = cycle.to_frame()
        cycle.columns = df.columns
        return df - cycle

    def convolution_filter(self, df):
        # delegate to standalone ConvolutionFilter class for backwards compatibility
        return ConvolutionFilter().transform(df)


class ConvolutionFilter(EmptyTransformer):
    """Apply convolution filter for smoothing time series.

    This is an irreversible filter that applies a weighted moving average
    using convolution_filter.

    Args:
        weight (float or list): If float, weight for current value (previous gets 1 - weight).
            If list, explicit weights for [current, lag1, lag2, ...] values.
            Weights are auto-normalized to sum to 1.0.
            Default is 0.75 (giving 0.25 to the previous value).
    """

    def __init__(self, weight=0.75, **kwargs):
        super().__init__(name="ConvolutionFilter")
        self.weight = weight

    def fit_transform(self, df):
        """Fit and Return Filtered DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self.transform(df)

    def transform(self, df):
        """Return filtered data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if isinstance(self.weight, (list, tuple)):
            weights = list(self.weight)
            weight_sum = sum(weights)
            if weight_sum != 1.0:
                weights = [w / weight_sum for w in weights]
            filt = [[w] * df.shape[1] for w in weights]
        else:
            complement = 1.0 - self.weight
            filt = [[self.weight] * df.shape[1], [complement] * df.shape[1]]
        result = convolution_filter(df, filt)
        return result.ffill().bfill()

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters for ConvolutionFilter.

        Args:
            method (str): 'random' for random params, 'fast' for faster options
        """
        if random.random() < 0.8:
            weight = random.choices(
                [0.75, 0.9, 0.8, 0.6, 0.5, 0.7, 0.85, 0.95, 0.975],
                weights=[0.3, 0.15, 0.15, 0.1, 0.05, 0.1, 0.1, 0.05, 0.025],
            )[0]
        else:
            n_lags = random.choice([3, 4, 5, 7])
            weight = [1.0 / (i + 1) for i in range(n_lags)]
        return {"weight": weight}


class HPFilter(EmptyTransformer):
    """Irreversible filters.

    Args:
        lamb (int): lambda for hpfilter
    """

    def __init__(self, part: str = "trend", lamb: float = 1600, **kwargs):
        super().__init__(name="HPFilter")
        self.part = part
        self.lamb = lamb

    def fit_transform(self, df):
        """Fit and Return Detrended DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self.transform(df)

    def transform(self, df):
        """Return detrended data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        from statsmodels.tsa.filters.hp_filter import hpfilter

        def _hpfilter_one_return(series, lamb=1600, part="trend"):
            """Convert filter to apply on pd DataFrame."""
            hp_cycle, hp_trend = hpfilter(series, lamb)
            if part == "cycle":
                return hp_cycle
            else:
                return hp_trend

        if df.isnull().values.any():
            raise ValueError("hpfilter does not handle null values.")
        df = df.apply(_hpfilter_one_return, lamb=self.lamb, part=self.part)
        return df

    @staticmethod
    def get_new_params(method: str = "random"):
        part = random.choices(["trend", "cycle"], weights=[0.98, 0.02])[0]
        lamb = random.choices(
            [1600, 6.25, 129600, 104976000000, 4, 16, 62.5, 1049760000000],
            weights=[0.5, 0.2, 0.2, 0.1, 0.025, 0.025, 0.025, 0.025],
        )[0]
        return {"part": part, "lamb": lamb}


class STLFilter(EmptyTransformer):
    """Irreversible filters.

    Args:
        decomp_type (str): which decomposition to use
        part (str): which part of decomposition to return
        seaonal (int): seaonsal component of STL
    """

    def __init__(
        self, decomp_type="STL", part: str = "trend", seasonal: int = 7, **kwargs
    ):
        super().__init__(name="STLFilter")
        self.part = part
        self.seasonal = seasonal
        self.decomp_type = decomp_type

    def fit_transform(self, df):
        """Fit and Return Detrended DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self.transform(df)

    def transform(self, df):
        """Return detrended data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        from statsmodels.tsa.seasonal import STL, seasonal_decompose

        if df.index.freq is None:
            freq = infer_frequency(df)
            df = df.asfreq(freq).ffill()

        def _stl_one_return(series, decomp_type="STL", seasonal=7, part="trend"):
            """Convert filter to apply on pd DataFrame."""
            if str(decomp_type).lower() == "stl":
                result = STL(series, seasonal=seasonal).fit()
            else:
                result = seasonal_decompose(series)
            if part == "seasonal":
                return result.seasonal
            elif part == "resid":
                return result.resid
            else:
                return result.trend

        if df.isnull().values.any():
            raise ValueError("STLFilter does not handle null values.")

        df = df.apply(
            _stl_one_return,
            decomp_type=self.decomp_type,
            seasonal=self.seasonal,
            part=self.part,
        )
        return df.ffill().bfill()

    @staticmethod
    def get_new_params(method: str = "random"):
        decomp_type = random.choices(["STL", "seasonal_decompose"], weights=[0.5, 0.5])[
            0
        ]
        part = random.choices(
            ["trend", "seasonal", "resid"], weights=[0.98, 0.02, 0.001]
        )[0]
        if decomp_type == "STL":
            seasonal = seasonal_int()
            if seasonal < 7 or method == "fast":
                seasonal = 7
            elif seasonal % 2 == 0:
                seasonal = seasonal - 1
            return {"decomp_type": decomp_type, "part": part, "seasonal": seasonal}
        else:
            return {"decomp_type": decomp_type, "part": part}


class SinTrend(EmptyTransformer):
    """Modelling sin."""

    def __init__(self, n_jobs=1, method='lm', **kwargs):
        super().__init__(name="SinTrend")
        self.n_jobs = n_jobs
        self.method = method

    @staticmethod
    def get_new_params(method: str = "random"):
        return {
            'method': random.choices(['lm', 'trf', 'dogbox'], [0.95, 0.025, 0.025])[0]
        }

    @staticmethod
    def fit_sin(tt, yy, method="lm"):
        """Fit sin to the input time sequence, and return fitting parameters "amp", "omega", "phase", "offset", "freq", "period" and "fitfunc"

        from user unsym @ https://stackoverflow.com/questions/16716302/how-do-i-fit-a-sine-curve-to-my-data-with-pylab-and-numpy
        """

        tt = np.array(tt)
        yy = np.array(yy)
        if len(tt) < 4:
            return {"amp": 0.0, "omega": 0.0, "phase": 0.0, "offset": np.mean(yy)}
        ff = np.fft.fftfreq(len(tt), (tt[1] - tt[0]))  # assume uniform spacing
        Fyy = abs(np.fft.fft(yy))
        guess_freq = abs(
            ff[np.argmax(Fyy[1:]) + 1]
        )  # excluding the zero frequency "peak", which is related to offset
        guess_amp = np.std(yy) * 2.0**0.5
        guess_offset = np.mean(yy)
        guess = np.array([guess_amp, 2.0 * np.pi * guess_freq, 0.0, guess_offset])

        def sinfunc(t, A, w, p, c):
            return A * np.sin(w * t + p) + c

        try:
            popt, pcov = curve_fit(
                sinfunc, tt, yy, p0=guess, maxfev=10000, method=method
            )
        except RuntimeError:
            # curve_fit failed to converge, fall back to the initial guess
            popt = guess
        A, w, p, c = popt
        # f = w/(2.*np.pi)
        # fitfunc = lambda t: A * np.sin(w*t + p) + c
        return {
            "amp": A,
            "omega": w,
            "phase": p,
            "offset": c,
        }  # , "freq": f, "period": 1./f, "fitfunc": fitfunc, "maxcov": np.max(pcov), "rawres": (guess,popt,pcov)}

    def fit(self, df):
        """Fits trend for later detrending
        Args:
            df (pandas.DataFrame): input dataframe
        """
        try:
            df = df.astype(float)
        except Exception:
            raise ValueError("Data Cannot Be Converted to Numeric Float")

        X = pd.to_numeric(df.index, errors="coerce", downcast="integer").values
        # make this faster (250 columns in 2.5 seconds isn't bad, though)
        cols = df.columns.tolist()
        parallel = True
        if self.n_jobs in [0, 1] or len(cols) < 100:
            parallel = False
        # joblib multiprocessing to loop through series
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if parallel:
                df_list = Parallel(n_jobs=self.n_jobs)(
                    delayed(self.fit_sin)(X, df[col].to_numpy(), method=self.method)
                    for col in cols
                )
            else:
                df_list = []
                for col in cols:
                    df_list.append(
                        self.fit_sin(X, df[col].to_numpy(), method=self.method)
                    )
        self.sin_params = pd.DataFrame(df_list)

        self.shape = df.shape
        return self

    def fit_transform(self, df):
        """Fits and Returns Detrended DataFrame
        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)

    def transform(self, df):
        """Returns detrended data
        Args:
            df (pandas.DataFrame): input dataframe
        """
        try:
            df = df.astype(float)
        except Exception:
            raise ValueError("Data Cannot Be Converted to Numeric Float")
        X = pd.to_numeric(df.index, errors="coerce", downcast="integer").to_numpy()

        """
        sin_df = []
        for index, row in self.sin_params.iterrows():
            sin_df.append(
                pd.DataFrame(
                    row["amp"] * np.sin(row["omega"] * X + row["phase"])
                    + row["offset"],
                    columns=[index],
                )
            )
        sin_df = pd.concat(sin_df, axis=1)
        """
        X = np.repeat(X[..., np.newaxis], df.shape[1], axis=1)
        sin_df = pd.DataFrame(
            self.sin_params['amp'].to_frame().to_numpy().T
            * np.sin(
                self.sin_params['omega'].to_frame().to_numpy().T * X
                + self.sin_params['phase'].to_frame().to_numpy().T
            ),
            columns=df.columns,
        )
        df_index = df.index
        df = df.astype(float).reset_index(drop=True) - sin_df.reset_index(drop=True)
        df.index = df_index
        return df

    def inverse_transform(self, df):
        """Returns data to original form
        Args:
            df (pandas.DataFrame): input dataframe
        """
        try:
            df = df.astype(float)
        except Exception:
            raise ValueError("Data Cannot Be Converted to Numeric Float")
        X = pd.to_numeric(df.index, errors="coerce", downcast="integer").to_numpy()
        X = np.repeat(X[..., np.newaxis], df.shape[1], axis=1)
        sin_df = pd.DataFrame(
            self.sin_params['amp'].to_frame().to_numpy().T
            * np.sin(
                self.sin_params['omega'].to_frame().to_numpy().T * X
                + self.sin_params['phase'].to_frame().to_numpy().T
            ),
            columns=df.columns,
        )

        df_index = df.index
        df = df.astype(float).reset_index(drop=True) + sin_df.reset_index(drop=True)
        df.index = df_index
        return df


class PositiveShift(EmptyTransformer):
    """Shift each series if necessary to assure all values >= 1.

    Args:
        log (bool): whether to include a log transform.
        center_one (bool): whether to shift to 1 instead of 0.
        squared (bool): whether to square (``**2``) values after shift.
    """

    def __init__(
        self, log: bool = False, center_one: bool = True, squared=False, **kwargs
    ):
        super().__init__(name="PositiveShift")
        self.log = log
        self.center_one = center_one
        self.squared = squared

    def fit(self, df):
        """Fits shift interval.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.log or self.center_one:
            shift_amount = df.min(axis=0) - 1
        else:
            shift_amount = df.min(axis=0)
        self.shift_amount = shift_amount.where(shift_amount < 0, 0).abs()

        return self

    def fit_transform(self, df):
        """Fit and Return Detrended DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)

    def transform(self, df):
        """Return detrended data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        df = df + self.shift_amount
        if self.squared:
            df = df**2
        if self.log:
            df_log = pd.DataFrame(np.log(df))
            return df_log
        else:
            return df

    def inverse_transform(self, df):
        """Return data to original form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.log:
            df = pd.DataFrame(np.exp(df))
        if self.squared:
            df = df**0.5
        df = df - self.shift_amount
        return df


class IntermittentOccurrence(EmptyTransformer):
    """Intermittent inspired binning predicts probability of not center.

    Does not inverse to original values!

    Args:
        center (str): one of "mean", "median", "midhinge", "geometric_mean"
    """

    def __init__(self, center: str = "median", **kwargs):
        super().__init__(name="IntermittentOccurrence")
        self.center = center

    @staticmethod
    def get_new_params(method: str = "random"):
        if method == "fast":
            choice = "mean"
        else:
            choice = random.choices(
                [
                    "mean",
                    "median",
                    "midhinge",
                    "geometric_mean",
                ],
                [0.4, 0.3, 0.25, 0.05],
                k=1,
            )[0]
        return {
            "center": choice,
        }

    def fit(self, df):
        """Fits shift interval.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.center == "mean":
            self.df_med = df.mean(axis=0)
        elif self.center == "midhinge":
            self.df_med = (df.quantile(0.75, axis=0) + df.quantile(0.25, axis=0)) / 2
        elif self.center == "geometric_mean":
            # Vectorized geometric mean: handle negative/zero values
            df_pos = df.copy()
            # Replace non-positive values with NaN for geometric mean calculation
            df_pos[df_pos <= 0] = np.nan
            # Geometric mean: exp(mean(log(x)))
            with np.errstate(divide='ignore', invalid='ignore'):
                log_vals = np.log(df_pos)
                self.df_med = np.exp(np.nanmean(log_vals, axis=0))
            # Fill NaN (from all non-positive columns) with regular mean as fallback
            self.df_med = pd.Series(self.df_med, index=df.columns)
            nan_mask = self.df_med.isna()
            if nan_mask.any():
                self.df_med[nan_mask] = df.loc[:, nan_mask].mean(axis=0)
        else:
            self.df_med = df.median(axis=0, skipna=True)
        self.upper_mean = df[df > self.df_med].mean(axis=0) - self.df_med
        self.lower_mean = df[df < self.df_med].mean(axis=0) - self.df_med
        self.lower_mean.fillna(0, inplace=True)
        self.upper_mean.fillna(0, inplace=True)
        return self

    def fit_transform(self, df):
        """Fit and Return Detrended DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)

    def transform(self, df):
        """0 if Median. 1 if > Median, -1 if less.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        temp = df.where(df >= self.df_med, -1)
        temp = temp.where(df <= self.df_med, 1).where(df != self.df_med, 0)
        return temp

    def inverse_transform(self, df):
        """Return data to original form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        invtrans_df = df.copy()

        invtrans_df = invtrans_df.where(df <= 0, self.upper_mean * df, axis=1)
        invtrans_df = invtrans_df.where(
            df >= 0, (self.lower_mean * df).abs() * -1, axis=1
        )
        invtrans_df = invtrans_df + self.df_med
        invtrans_df = invtrans_df.where(df != 0, self.df_med, axis=1)
        return invtrans_df


def _restore_lagged_cumulative(seeds, increments, skip_missing=False):
    """Solve y[t] = y[t - lag] + increments[t] for each series.

    Each position modulo lag has an independent running sum, starting from
    the corresponding seed. Pad only the final block, after all real rows.
    """
    lag = len(seeds)
    rows, columns = increments.shape
    if rows <= lag:
        return seeds[:rows] + increments
    padding = (-rows) % lag
    if padding:
        increments = np.pad(increments, ((0, padding), (0, 0)))
    blocks = increments.reshape(-1, lag, columns)
    if skip_missing:
        # Match pandas cumsum: leave gaps missing and resume after each gap.
        sums = np.nancumsum(blocks, axis=0)
        sums[np.isnan(blocks)] = np.nan
    else:
        sums = np.cumsum(blocks, axis=0)
    sums += seeds
    return sums.reshape(-1, columns)[:rows]


class RollingMeanTransformer(EmptyTransformer):
    """Attempt at Rolling Mean with built-in inverse_transform for time series
    inverse_transform can only be applied to the original series, or an immediately following forecast
    Does not play well with data with NaNs
    Inverse transformed values returned will also not return as 'exactly' equals due to floating point imprecision.

    Args:
        window (int): number of periods to take mean over
        fixed (bool): if True, don't inverse to volatile state
        macro_micro (bool): if True, split on rolling trend vs remainder and later recombine. Overrides fixed arg.
        mean_type (str): "arithmetic" or "geometric". Inverting geometric means
            without a micro component requires positive values.
    """

    def __init__(
        self,
        window: int = 10,
        fixed: bool = True,
        macro_micro: bool = False,
        suffix: str = "_lltmicro",
        center: bool = False,
        mean_type: str = "arithmetic",
        **kwargs,
    ):
        super().__init__(name="RollingMeanTransformer")
        self.window = window
        self.fixed = fixed
        self.macro_micro = macro_micro
        self.suffix = suffix
        self.center = center
        self.mean_type = mean_type

    @staticmethod
    def get_new_params(method: str = "random"):
        bool_c = random.choices([True, False], [0.95, 0.05])[0]
        center = random.choices([True, False], [0.5, 0.5])[0]
        if not bool_c:
            # fixed=False must invert forecasts, which centered windows cannot do (see fit)
            center = False
        macro_micro = random.choices([True, False], [0.2, 0.8])[0]
        if macro_micro:
            choice = random.choice([3, 7, 10, 12, 28, 90, 180, 360])
        elif method == "fast":
            choice = random.choice([3, 7, 10, 12, 90])
        else:
            choice = seasonal_int(include_one=False)
        return {
            "fixed": bool_c,
            "window": choice,
            "macro_micro": macro_micro,
            "center": center,
            "mean_type": random.choices(["arithmetic", "geometric"], [0.95, 0.05])[0],
        }

    def fit(self, df):
        """Fits.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.shape = df.shape
        self.fit_start_index = df.index[0]
        if not self.macro_micro:
            if not self.fixed and self.center:
                # a centered window's rolling mean at the forecast edge needs future values, so it cannot be inverted
                raise ValueError(
                    "RollingMeanTransformer fixed=False requires center=False to invert forecasts"
                )
            if not self.fixed and self.mean_type == "geometric" and (df <= 0).any().any():
                raise ValueError("Inverting geometric means requires positive observations")
            self.last_values = df.tail(self.window).ffill().bfill()
            self.first_values = df.head(self.window).ffill().bfill()

        return self

    def transform(self, df):
        """Returns rolling data
        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.mean_type == "geometric":
            # Vectorized geometric mean for rolling windows
            # Handle non-positive values by replacing with NaN
            df_pos = df.copy()
            df_pos[df_pos <= 0] = np.nan
            with np.errstate(divide='ignore', invalid='ignore'):
                log_df = np.log(df_pos)
                # Rolling mean of logs, then exponentiate
                macro = log_df.rolling(
                    window=self.window, min_periods=1, center=self.center
                ).mean()
                macro = np.exp(macro)
            # For any NaN results (from all non-positive windows), fallback to arithmetic mean
            nan_mask = macro.isna()
            if nan_mask.any().any():
                arith_macro = df.rolling(
                    window=self.window, min_periods=1, center=self.center
                ).mean()
                macro = macro.where(~nan_mask, arith_macro)
        else:
            macro = df.rolling(
                window=self.window, min_periods=1, center=self.center
            ).mean()

        if self.macro_micro:
            self.columns = df.columns
            micro = (df - macro).rename(columns=lambda x: str(x) + self.suffix)
            return pd.concat([macro, micro], axis=1)
        else:
            return macro

    def fit_transform(self, df):
        """Fits and Returns Magical DataFrame
        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Returns data to original *or* forecast form

        Args:
            df (pandas.DataFrame): input dataframe
            trans_method (str): whether to inverse on original data, or on a following sequence
                - 'original' return original data to original numbers
                - 'forecast' inverse the transform on a dataset immediately following the original
        """
        if self.macro_micro:
            macro = df[self.columns]
            # micro names are built as str(label) + suffix in transform; select by that exact name and
            # restore the original labels positionally, so non-str labels (e.g. int) round-trip
            micro = df[[str(x) + self.suffix for x in self.columns]]
            micro.columns = self.columns
            return macro + micro
        elif self.fixed:
            return df
        elif self.mean_type == "geometric" and (df <= 0).any().any():
            raise ValueError("Inverting geometric means requires positive means")
        elif trans_method == "original" or (
            len(df.index) > 0 and df.index[0] == self.fit_start_index
        ):
            return self._invert_in_sample(df)
        else:
            return self._invert_forecast(df)

    def _invert_in_sample(self, df):
        """Start with the original first window, then invert successive changes in its sum."""
        window = self.window
        seeds = self.first_values.loc[:, df.columns].to_numpy(dtype=float)[:len(df)]
        means = df.to_numpy(dtype=float)
        geometric = self.mean_type == "geometric"
        if geometric:
            means = np.log(means)
            seeds = np.log(seeds)
        increments = window * np.diff(means[window - 1 :], axis=0)
        restored = _restore_lagged_cumulative(seeds, increments)
        values = np.vstack([seeds, restored])
        return pd.DataFrame(
            np.exp(values) if geometric else values, index=df.index, columns=df.columns
        )

    def _invert_forecast(self, df):
        """The change in a rolling sum equals the incoming value minus the outgoing one."""
        seeds = self.last_values.loc[:, df.columns].to_numpy(dtype=float)
        means = df.to_numpy(dtype=float)
        geometric = self.mean_type == "geometric"
        if geometric:
            # Geometric means are arithmetic means in log space.
            seeds = np.log(seeds)
            means = np.log(means)

        # Before the first full window the count grows and no value leaves.
        counts = np.minimum(self.window, len(seeds) + np.arange(1, len(df) + 1))
        increments = np.diff(
            means * counts[:, None], axis=0, prepend=seeds.sum(axis=0, keepdims=True)
        )
        if len(seeds) < self.window:
            seeds = np.pad(seeds, ((self.window - len(seeds), 0), (0, 0)))
        restored = _restore_lagged_cumulative(seeds, increments)
        return pd.DataFrame(
            np.exp(restored) if geometric else restored, index=df.index, columns=df.columns
        )


class SeasonalDifference(EmptyTransformer):
    """Remove seasonal component.

    "Oh that's nice - ash on my tomatoes!" - Pippin

    Args:
        lag_1 (int): length of seasonal period to remove.
        method (str): 'LastValue', 'Mean', 'Median' to construct seasonality
    """

    def __init__(self, lag_1: int = 7, method: str = "LastValue", **kwargs):
        super().__init__(name="SeasonalDifference")
        self.lag_1 = int(abs(lag_1))
        self.method = method

    @staticmethod
    def get_new_params(method: str = "random"):
        method_c = random.choices(
            ["LastValue", "Mean", "Median", 2, 5, 20], [0.5, 0.2, 0.2, 0.1, 0.1, 0.1]
        )[0]
        if method == "fast":
            choice = random.choice([7, 12])
        else:
            choice = seasonal_int(include_one=False)
        return {"lag_1": choice, "method": method_c}

    def fit(self, df):
        """Fits.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        df_length = df.shape[0]

        if self.method in ["Mean", "Median"]:
            df2 = df.copy()
            tile_index = np.tile(
                np.arange(self.lag_1), int(np.ceil(df_length / self.lag_1))
            )
            tile_index = tile_index[len(tile_index) - (df_length) :]
            df2.index = tile_index
            if self.method == "Median":
                self.tile_values_lag_1 = df2.groupby(level=0).median()
            else:
                self.tile_values_lag_1 = df2.groupby(level=0).mean()
        elif isinstance(self.method, (int, float)):
            # do an exponential weighting with given span
            arr = np.asarray(df)
            N = self.lag_1
            span = self.method
            num_slices = arr.shape[0] // N
            if num_slices < 1:
                arr = np.tile(arr, (int(np.ceil(N / arr.shape[0])), 1))[-N:]
                num_slices = 1
            # (slices, lag size, num seriesd)
            arr_3d = arr[-(num_slices * N) :].reshape(num_slices, N, -1)
            alpha = 2 / (span + 1)
            weights = (alpha * (1 - alpha) ** np.arange(num_slices))[::-1]
            self.tile_values_lag_1 = np.sum(
                arr_3d * weights[:, np.newaxis, np.newaxis], axis=0
            ) / np.sum(weights)
        elif self.method in ['lastvalue', 'LastValue', 'last_value']:
            self.tile_values_lag_1 = df.tail(self.lag_1)
        else:
            raise ValueError(
                f"SeasonalDifference method '{self.method}' not recognized"
            )
        return self

    def transform(self, df):
        """Returns rolling data
        Args:
            df (pandas.DataFrame): input dataframe
        """
        tile_len = self.tile_values_lag_1.shape[0]  # self.lag_1
        df_len = df.shape[0]
        sdf = pd.DataFrame(
            np.tile(self.tile_values_lag_1, (int(np.ceil(df_len / tile_len)), 1))
        )
        #
        sdf = sdf.tail(df_len)
        sdf.index = df.index
        sdf.columns = df.columns
        return df - sdf

    def fit_transform(self, df):
        """Fits and Returns Magical DataFrame
        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Returns data to original *or* forecast form

        Args:
            df (pandas.DataFrame): input dataframe
            trans_method (str): whether to inverse on original data, or on a following sequence
                - 'original' return original data to original numbers
                - 'forecast' inverse the transform on a dataset immediately following the original
        """
        tile_len = self.tile_values_lag_1.shape[0]
        df_len = df.shape[0]
        sdf = pd.DataFrame(
            np.tile(self.tile_values_lag_1, (int(np.ceil(df_len / tile_len)), 1))
        )
        if trans_method == "original":
            sdf = sdf.tail(df_len)
        else:
            sdf = sdf.head(df_len)
        sdf.index = df.index
        sdf.columns = df.columns
        return df + sdf


class DatepartRegressionTransformer(EmptyTransformer):
    """Remove a regression on datepart from the data. See tools.seasonal.date_part"""

    # TODO: support passing in future_regressor via GeneralTransformer, use regression types like ARDL

    def __init__(
        self,
        regression_model: dict = {
            "model": "DecisionTree",
            "model_params": {"max_depth": 5, "min_samples_split": 2},
        },
        datepart_method: str = "expanded",
        polynomial_degree: int = None,
        transform_dict: dict = None,
        holiday_country: list = None,
        holiday_countries_used: bool = False,
        lags: int = None,
        forward_lags: int = None,
        n_jobs: int = 1,
        **kwargs,
    ):
        super().__init__(name="DatepartRegressionTransformer")
        self.regression_model = regression_model
        self.datepart_method = datepart_method
        self.polynomial_degree = polynomial_degree
        self.transform_dict = transform_dict
        self.holiday_country = holiday_country
        self.holiday_countries_used = holiday_countries_used
        self.lags = lags
        self.forward_lags = forward_lags
        self.n_jobs = n_jobs

    @staticmethod
    def get_new_params(method: str = "random", holiday_countries_used=None):
        datepart_choice = random_datepart(method=method)
        if datepart_choice in ["simple", "simple_2", "recurring"]:
            polynomial_choice = random.choices([None, 2], [0.5, 0.2])[0]
        else:
            polynomial_choice = None

        if method in ["all", "deep"]:
            choice = generate_regressor_params()
        elif method == "fast":
            choice = generate_regressor_params(
                model_dict={
                    "ElasticNet": 0.5,
                    "DecisionTree": 0.25,
                    # "KNN": 0.002,  # simply uses too much memory at scale
                }
            )
        else:
            choice = generate_regressor_params(
                model_dict={
                    "ElasticNet": 0.25,
                    "DecisionTree": 0.25,
                    "KNN": 0.1,
                    "MLP": 0.2,
                    "RandomForest": 0.2,
                    "ExtraTrees": 0.25,
                    "SVM": 0.1,
                    "RadiusNeighbors": 0.1,
                    'MultioutputGPR': 0.0001,
                    "ElasticNetwork": 0.05,
                }
            )
        if holiday_countries_used is None:
            holiday_countries_used = random.choices([True, False], [0.3, 0.7])[0]

        return {
            "regression_model": choice,
            "datepart_method": datepart_choice,
            "polynomial_degree": polynomial_choice,
            "transform_dict": random_cleaners(),
            "holiday_countries_used": holiday_countries_used,
            'lags': random.choices([None, 1, 2, 3, 4], [0.9, 0.05, 0.05, 0.02, 0.02])[
                0
            ],
            'forward_lags': random.choices(
                [None, 1, 2, 3, 4], [0.9, 0.05, 0.05, 0.02, 0.02]
            )[0],
        }

    def fit(self, df, regressor=None):
        """Fits trend for later detrending.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        df_local = df.copy()
        try:
            df_local = df_local.astype(float)
        except Exception:
            raise ValueError("Data Cannot Be Converted to Numeric Float")
        # handle NaN
        nan_mask = np.isnan(df_local)
        nan_mask_all = nan_mask.all(axis=1)
        nan_mask_any = nan_mask.any(axis=1)
        sum_nan_all = np.sum(nan_mask_all)
        self.full_nan_rows = sum_nan_all > 0
        self.partial_nan_rows = np.sum(nan_mask_any) > sum_nan_all
        if self.full_nan_rows and not self.partial_nan_rows:
            # this is the simplest if just all NaN rows, drop
            df_local = df_local[~nan_mask_all]

        if self.transform_dict is not None:
            model = GeneralTransformer(**self.transform_dict)
            y = model.fit_transform(df_local)
            # Some transforms (e.g. Slice) reduce the row count. Sync df_local
            # and regressor to y's index so X and y have the same length.
            if isinstance(y, pd.DataFrame) and len(y) != len(df_local):
                df_local = df_local.reindex(y.index)
        else:
            y = df_local.to_numpy()
        y_frame = y
        regressor = self._align_regressor_to_index(regressor, df_local.index)
        if y.shape[1] == 1:
            y = np.asarray(y).ravel()
        X = date_part(
            df_local.index,
            method=self.datepart_method,
            polynomial_degree=self.polynomial_degree,
            lags=self.lags,
            forward_lags=self.forward_lags,
        )
        if self.holiday_country is not None and self.holiday_countries_used:
            X = pd.concat(
                [
                    X,
                    holiday_flag(
                        df_local.index,
                        country=self.holiday_country,
                        encode_holiday_type=True,
                    ),
                ],
                axis=1,
            )
        if regressor is not None:
            X = pd.concat([X, regressor], axis=1)
        multioutput = True
        if self.partial_nan_rows:
            # process into a single output approach
            X = np.repeat(X.to_numpy(), y.shape[1], axis=0)
            # add a (hopefully not too massive) series ID encoder. This will not scale well to large multivariate
            # X = np.concatenate([X, np.repeat(np.eye(y.shape[1]), df_local.shape[0], axis=0)], axis=1)
            X = np.concatenate(
                [X, np.tile(np.eye(y.shape[1]), df_local.shape[0]).T], axis=1
            )
            y = np.asarray(y).flatten()
            y_mask = np.isnan(y)
            y = y[~y_mask]
            X = X[~y_mask]
            multioutput = False
        else:
            if y.ndim < 2:
                multioutput = False
            elif y.shape[1] < 2:
                multioutput = False
        self.X = X  # diagnostic
        self.model = retrieve_regressor(
            regression_model=self.regression_model,
            verbose=0,
            verbose_bool=False,
            random_seed=2020,
            multioutput=multioutput,
            n_jobs=self.n_jobs,
        )
        self.model = self.model.fit(
            X.fillna(0) if isinstance(X, pd.DataFrame) else np.nan_to_num(X),
            y.fillna(0) if isinstance(y, pd.DataFrame) else np.nan_to_num(y),
        )
        self.feature_columns_ = list(X.columns) if isinstance(X, pd.DataFrame) else None
        # transform_dict entries such as ReconciliationTransformer append
        # aggregate series, so the model can predict wider than df
        self.target_columns_ = (
            list(y_frame.columns) if isinstance(y_frame, pd.DataFrame) else None
        )
        self.shape = df_local.shape
        return self

    @staticmethod
    def _align_regressor_to_index(regressor, target_index):
        """Force auxiliary regressors onto the model index before joining."""
        if regressor is None:
            return None
        if isinstance(regressor, pd.Series):
            regressor = regressor.to_frame()
        if not isinstance(regressor, pd.DataFrame):
            return regressor
        if not regressor.index.is_unique:
            regressor = regressor.groupby(level=0, sort=False).mean()
        if not regressor.columns.is_unique:
            regressor = regressor.T.groupby(level=0, sort=False).mean().T
        if not regressor.index.equals(target_index):
            regressor = regressor.reindex(target_index)
        return regressor

    def _align_feature_frame(self, X):
        """Restore the fit-time feature schema for sklearn models with name checks."""
        feature_columns = getattr(self, 'feature_columns_', None)
        if feature_columns is None or not isinstance(X, pd.DataFrame):
            return X
        if not X.columns.equals(pd.Index(feature_columns)):
            X = X.reindex(columns=feature_columns, fill_value=0.0)
        return X

    def impute(self, df, regressor=None):
        """Fill Missing. Needs to have same general pattern of missingness (full rows of NaN only or scattered NaN) as was present during .fit()"""
        regressor = self._align_regressor_to_index(regressor, df.index)
        X = date_part(
            df.index,
            method=self.datepart_method,
            polynomial_degree=self.polynomial_degree,
            lags=self.lags,
            forward_lags=self.forward_lags,
        )
        if self.holiday_country is not None and self.holiday_countries_used:
            X = pd.concat(
                [
                    X,
                    holiday_flag(
                        df.index, country=self.holiday_country, encode_holiday_type=True
                    ),
                ],
                axis=1,
            )
        if regressor is not None:
            X = pd.concat([X, regressor], axis=1)
        X = self._align_feature_frame(X)
        if self.partial_nan_rows:
            # process into a single output approach
            X = np.repeat(X.to_numpy(), self.shape[1], axis=0)
            X = np.concatenate(
                [X, np.tile(np.eye(self.shape[1]), df.shape[0]).T], axis=1
            )

        pred = self.model.predict(
            X.fillna(0) if isinstance(X, pd.DataFrame) else np.nan_to_num(X)
        )
        if self.partial_nan_rows:
            pred = pred.reshape(-1, df.shape[1])
        y = pd.DataFrame(pred, columns=df.columns, index=df.index)
        # np.where(np.isnan(df), y, df)
        return df.where(~df.isnull(), y)

    def fit_transform(self, df, regressor=None):
        """Fit and Return Detrended DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df, regressor=regressor)
        return self.transform(df, regressor=regressor)

    def transform(self, df, regressor=None):
        """Return detrended data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        try:
            df = df.astype(float)
        except Exception:
            raise ValueError("Data Cannot Be Converted to Numeric Float")

        regressor = self._align_regressor_to_index(regressor, df.index)
        X = date_part(
            df.index,
            method=self.datepart_method,
            polynomial_degree=self.polynomial_degree,
            lags=self.lags,
            forward_lags=self.forward_lags,
        )
        if self.holiday_country is not None and self.holiday_countries_used:
            X = pd.concat(
                [
                    X,
                    holiday_flag(
                        df.index, country=self.holiday_country, encode_holiday_type=True
                    ),
                ],
                axis=1,
            )
        if regressor is not None:
            X = pd.concat([X, regressor], axis=1)
        X = self._align_feature_frame(X)
        if self.partial_nan_rows:
            # process into a single output approach
            X = np.repeat(X.to_numpy(), self.shape[1], axis=0)
            X = np.concatenate(
                [X, np.tile(np.eye(self.shape[1]), df.shape[0]).T], axis=1
            )
        # X.columns = [str(xc) for xc in X.columns]
        pred = self.model.predict(
            X.fillna(0) if isinstance(X, pd.DataFrame) else np.nan_to_num(X)
        )
        if self.partial_nan_rows:
            pred = pred.reshape(-1, df.shape[1])
        df = df - self._predictions_to_frame(pred, df)
        return df

    def _predictions_to_frame(self, pred, df):
        """Frame model output against df's columns.

        transform_dict entries such as ReconciliationTransformer append aggregate
        series, so the fitted targets can be wider than df.
        """
        # the result is added to / subtracted from df, so one non-finite
        # prediction (corrupt input rows, a diverging model) would spread
        # across the whole forecast. Zero leaves those cells untouched.
        pred = np.nan_to_num(
            np.asarray(pred, dtype=float), nan=0.0, posinf=0.0, neginf=0.0
        )
        target_columns = getattr(self, "target_columns_", None)
        if (
            target_columns is not None
            and pred.ndim > 1
            and pred.shape[1] == len(target_columns)
            and len(target_columns) != df.shape[1]
        ):
            y = pd.DataFrame(pred, columns=target_columns, index=df.index)
            return y.reindex(columns=df.columns, fill_value=0.0)
        return pd.DataFrame(pred, columns=df.columns, index=df.index)

    def inverse_transform(self, df, regressor=None):
        """Return data to original form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        try:
            df = df.astype(float)
        except Exception:
            raise ValueError("Data Cannot Be Converted to Numeric Float")

        regressor = self._align_regressor_to_index(regressor, df.index)
        X = date_part(
            df.index,
            method=self.datepart_method,
            polynomial_degree=self.polynomial_degree,
            lags=self.lags,
            forward_lags=self.forward_lags,
        )
        if self.holiday_country is not None and self.holiday_countries_used:
            X = pd.concat(
                [
                    X,
                    holiday_flag(
                        df.index, country=self.holiday_country, encode_holiday_type=True
                    ),
                ],
                axis=1,
            )
        if regressor is not None:
            X = pd.concat([X, regressor], axis=1)
        X = self._align_feature_frame(X)
        if self.partial_nan_rows:
            # process into a single output approach
            X = np.repeat(X.to_numpy(), self.shape[1], axis=0)
            X = np.concatenate(
                [X, np.tile(np.eye(self.shape[1]), df.shape[0]).T], axis=1
            )
        pred = self.model.predict(
            X.fillna(0) if isinstance(X, pd.DataFrame) else np.nan_to_num(X)
        )
        if self.partial_nan_rows:
            pred = pred.reshape(-1, df.shape[1])
        df = df + self._predictions_to_frame(pred, df)
        return df


DatepartRegression = DatepartRegressionTransformer


class DifferencedTransformer:
    """Difference from lag n value.
    inverse_transform can only be applied to the original series, or an immediately following forecast.

    Args:
        lag (int): number of periods to shift.
        fill (str): method to fill NaN values created by differencing, options: 'bfill', 'zero'.
    """

    def __init__(self, lag=1, fill='bfill'):
        self.name = "DifferencedTransformer"
        self.lag = lag
        self.fill = fill
        self.last_values = None
        self.first_values = None

    @staticmethod
    def get_new_params(method: str = "random"):
        method_c = random.choices(["bfill", "zero", "one"], [0.5, 0.2, 0.01])[0]
        choice = random.choices([1, 2, 7], [0.8, 0.1, 0.1])[0]
        return {"lag": choice, "fill": method_c}

    def fit(self, df):
        """Fit.
        Args:
            df (pandas.DataFrame): input dataframe.
        """
        if self.lag < 1:
            raise ValueError("DifferencedTransformer requires a positive lag")
        if len(df) < self.lag:
            raise ValueError(
                f"DifferencedTransformer lag ({self.lag}) cannot exceed fitted history length ({len(df)})"
            )
        self.last_values = df.iloc[-self.lag :]
        self.first_values = df.iloc[: self.lag]
        return self

    def transform(self, df):
        """Return differenced data.

        Args:
            df (pandas.DataFrame): input dataframe.
        """
        differenced = df.diff(self.lag)
        if self.fill == 'bfill':
            return differenced.bfill().fillna(0)
        elif self.fill == 'zero':
            return differenced.fillna(0)
        elif self.fill == 'one':
            return differenced.fillna(1)
        else:
            raise ValueError(
                f"DifferencedTransformer fill method {self.fill} not recognized"
            )

    def fit_transform(self, df):
        """Fits and returns differenced DataFrame.
        Args:
            df (pandas.DataFrame): input dataframe.
        """
        self.fit(df)
        return self.transform(df)

    def inverse_transform(self, df, trans_method="forecast"):
        """Returns data to original *or* forecast form

        Args:
            df (pandas.DataFrame): input dataframe.
            trans_method (str): whether to inverse on original data, or on a following sequence
                - 'original' return original data to original numbers
                - 'forecast' inverse the transform on a dataset immediately following the original.
        """
        if trans_method == "original":
            seeds = self.first_values.loc[:, df.columns].to_numpy(dtype=float)[:len(df)]
            differences = df.iloc[self.lag :]
        elif trans_method == "forecast":
            seeds = self.last_values.loc[:, df.columns].to_numpy(dtype=float)
            differences = df
        else:
            raise ValueError("Invalid transformation method specified.")

        values = _restore_lagged_cumulative(
            seeds, differences.to_numpy(dtype=float), skip_missing=True
        )
        if trans_method == "original":
            values = np.vstack([seeds, values])
        return pd.DataFrame(values, index=df.index, columns=df.columns)


class PctChangeTransformer(EmptyTransformer):
    """% Change of Data.

    Warning:
        Because % change doesn't play well with zeroes, zeroes are replaced by positive of the lowest non-zero value.
        Inverse transformed values returned will also not return as 'exactly' equals due to floating point imprecision.
        inverse_transform can only be applied to the original series, or an immediately following forecast
    """

    def __init__(self, **kwargs):
        super().__init__(name="PctChangeTransformer")

    def fit(self, df):
        """Fits.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        temp = (
            df.replace([0], np.nan).fillna((df[df != 0]).abs().min(axis=0)).fillna(0.1)
        )
        self.last_values = temp.tail(1)
        self.first_values = temp.head(1)
        return self

    def transform(self, df):
        """Returns changed data
        Args:
            df (pandas.DataFrame): input dataframe
        """
        df = df.replace([0], np.nan)
        df = df.fillna((df[df != 0]).abs().min(axis=0)).fillna(0.1)
        df = df.pct_change(periods=1).fillna(0)
        df = df.replace([np.inf, -np.inf], 0)
        return df

    def fit_transform(self, df):
        """Fit and Return *Magical* DataFrame.
        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Returns data to original *or* forecast form

        Args:
            df (pandas.DataFrame): input dataframe
            trans_method (str): whether to inverse on original data, or on a following sequence
                - 'original' return original data to original numbers
                - 'forecast' inverse the transform on a dataset immediately following the original
        """
        df = (df + 1).replace([0], np.nan)
        df = df.fillna((df[df != 0]).abs().min()).fillna(0.1)

        # add last values, group by lag, cumprod
        if trans_method == "original":
            df = pd.concat([self.first_values, df.tail(df.shape[0] - 1)], axis=0)
            return df.cumprod()
        else:
            df_len = df.shape[0]
            df = pd.concat([self.last_values, df], axis=0)
            return df.cumprod().tail(df_len)


class CumSumTransformer(EmptyTransformer):
    """Cumulative Sum of Data.

    Warning:
        Inverse transformed values returned will also not return as 'exactly' equals due to floating point imprecision.
        inverse_transform can only be applied to the original series, or an immediately following forecast
    """

    def __init__(self, **kwargs):
        super().__init__(name="CumSumTransformer")

    def fit(self, df):
        """Fits.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        # self.last_values = df.tail(1)
        self.first_values = df.head(1)
        return self

    def transform(self, df):
        """Returns changed data
        Args:
            df (pandas.DataFrame): input dataframe
        """
        trans = df.cumsum(skipna=True)
        self.last_value_trans = trans.tail(1).copy()
        return trans

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame
        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Returns data to original *or* forecast form

        Args:
            df (pandas.DataFrame): input dataframe
            trans_method (str): whether to inverse on original data, or on a following sequence
                - 'original' return original data to original numbers
                - 'forecast' inverse the transform on a dataset immediately following the original
        """

        if trans_method == "original":
            df = pd.concat(
                [self.first_values, (df - df.shift(1)).tail(df.shape[0] - 1)], axis=0
            )
            return df
        else:
            df_len = df.shape[0]
            df = pd.concat([self.last_value_trans, df], axis=0)
            df = df - df.shift(1)
            return df.tail(df_len)


class ClipOutliers(EmptyTransformer):
    """PURGE THE OUTLIERS.

    Args:
        method (str): "clip" or "remove"
        std_threshold (float): number of std devs from mean to call an outlier
        fillna (str): fillna method to use per tools.impute.FillNA
    """

    def __init__(
        self,
        method: str = "clip",
        std_threshold: float = 4,
        fillna: str = None,
        **kwargs,
    ):
        super().__init__(name="ClipOutliers")
        self.method = method
        self.std_threshold = std_threshold
        self.fillna = fillna

    @staticmethod
    def get_new_params(method: str = "random"):
        fillna_c = None
        if method == "fast":
            method_c = "clip"
            choice = random.choices(
                [
                    "GLS",
                    "Linear",
                ],
                [
                    0.5,
                    0.5,
                ],
                k=1,
            )[0]
        else:
            method_c = random.choice(["clip", "remove"])
            if method_c == "remove":
                fillna_c = random.choice(["ffill", "mean", "rolling_mean_24"])
        choice = random.choices(
            [1, 2, 3, 3.25, 3.5, 3.75, 4, 4.5, 5],
            [0.1, 0.2, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1, 0.1],
            k=1,
        )[0]
        return {
            "method": method_c,
            "std_threshold": choice,
            "fillna": fillna_c,
        }

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.df_std = df.std(axis=0, skipna=True)
        self.df_mean = df.mean(axis=0, skipna=True)
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.method == "remove":
            df2 = df[np.abs(df - self.df_mean) <= (self.std_threshold * self.df_std)]
        else:
            # splitting it is a bit more memory efficienty if slightly slower
            lower = self.df_mean - (self.df_std * self.std_threshold)
            df2 = df.where(df >= lower, lower, axis=1)
            upper = self.df_mean + (self.df_std * self.std_threshold)
            df2 = df2.where(df2 <= upper, upper, axis=1)
            # df2 = df.clip(lower=lower, upper=upper, axis=1)

        if self.fillna is not None:
            df2 = FillNA(df2, method=self.fillna, window=10)
        return df2

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)


class Round(EmptyTransformer):
    """Round all values. Convert into Integers if decimal <= 0.

    Inverse_transform will not undo the transformation!

    Args:
        method (str): only "middle", in future potentially up/ceiling floor/down
        decimals (int): number of decimal places to round to.
        on_transform (bool): perform rounding on transformation
        on_inverse (bool): perform rounding on inverse transform
    """

    def __init__(
        self,
        decimals: int = 0,
        on_transform: bool = False,
        on_inverse: bool = True,
        force_int: bool = False,
        **kwargs,
    ):
        super().__init__(name="Round")
        self.decimals = int(decimals)
        self.on_transform = on_transform
        self.on_inverse = on_inverse
        self.force_int = force_int

    @staticmethod
    def get_new_params(method: str = "random"):
        on_inverse_c = bool(random.getrandbits(1))
        on_transform_c = bool(random.getrandbits(1))
        if not on_inverse_c and not on_transform_c:
            on_inverse_c = True
        choice = random.choices([-2, -1, 0, 1, 2], [0.1, 0.2, 0.4, 0.2, 0.1], k=1)[0]
        return {
            "decimals": choice,
            "on_transform": on_transform_c,
            "on_inverse": on_inverse_c,
        }

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.on_transform:
            df = df.round(decimals=self.decimals)
            if self.force_int:
                df = df.astype(int)
        return df

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.on_inverse:
            df = df.round(decimals=self.decimals)
            if self.force_int:
                df = df.astype(int)
        return df

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)


class Slice(EmptyTransformer):
    """Take the .tail() of the data returning only most recent values.

    Inverse_transform will not undo the transformation!

    Args:
        method (str): only "middle", in future potentially up/ceiling floor/down
        forecast_length (int): forecast horizon, scales some slice windows
    """

    def __init__(
        self,
        method: str = "100",
        forecast_length: int = 30,
        **kwargs,
    ):
        super().__init__(name="Slice")
        self.method = method
        self.forecast_length = forecast_length

    @staticmethod
    def get_new_params(method: str = "random"):
        if method == "fast":
            choice = random.choices([100, 0.5, 0.2], [0.3, 0.5, 0.2], k=1)[0]
        else:
            choice = random.choices(
                [100, 0.5, 0.8, 0.9, 0.3, "3forecastlength"],
                [0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
                k=1,
            )[0]
        return {
            "method": choice,
        }

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        df = simple_context_slicer(
            df,
            method=self.method,
            forecast_length=self.forecast_length,
        )
        return df

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)


class Discretize(EmptyTransformer):
    """Round/convert data to bins.

    Args:
        discretization (str): method of binning to apply
            None - no discretization
            'center' - values are rounded to center value of each bin
            'lower' - values are rounded to lower range of closest bin
            'upper' - values are rounded up to upper edge of closest bin
            'sklearn-quantile', 'sklearn-uniform', 'sklearn-kmeans' - sklearn kbins discretizer
        n_bins (int): number of bins to group data into.
        nan_flag (bool): set to True if this has to run on NaN values
    """

    def __init__(
        self, discretization: str = "center", n_bins: int = 10, nan_flag=False, **kwargs
    ):
        super().__init__(name="Discretize")
        self.discretization = discretization
        self.n_bins = n_bins
        self.nan_flag = nan_flag

    @staticmethod
    def get_new_params(method: str = "random"):
        if method == "fast":
            choice = random.choice(["center", "upper", "lower"])
            n_bin_c = random.choice([5, 10, 20])
        else:
            choice = random.choices(
                [
                    "center",  # more memory intensive
                    "upper",
                    "lower",
                    "sklearn-quantile",
                    "sklearn-uniform",
                    "sklearn-kmeans",
                ],
                [0.1, 0.3, 0.3, 0.1, 0.1, 0.1],
                k=1,
            )[0]
            n_bin_c = random.choice([5, 10, 20, 50])
        return {
            "discretization": choice,
            "n_bins": n_bin_c,
        }

    def _fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.discretization not in [None, "None"]:
            self.df_index = df.index
            self.df_colnames = df.columns
            if self.discretization in [
                "sklearn-quantile",
                "sklearn-uniform",
                "sklearn-kmeans",
            ]:
                from sklearn.preprocessing import KBinsDiscretizer

                self.kbins_discretizer = KBinsDiscretizer(
                    n_bins=self.n_bins,
                    encode="ordinal",
                    strategy=self.discretization.split("-")[1],
                )
                df = pd.DataFrame(self.kbins_discretizer.fit_transform(df))
                df.index = self.df_index
                df.columns = self.df_colnames
                self.bin_min = df.min(axis=0)
                self.bin_max = df.max(axis=0)
            else:
                quantiles = np.linspace(0, 1, self.n_bins + 1)
                if self.nan_flag:
                    bins = np.nanquantile(df, quantiles, axis=0, keepdims=True)
                else:
                    bins = np.quantile(df, quantiles, axis=0, keepdims=True)
                if self.discretization == "center":
                    bins = (bins[1:] + bins[:-1]) / 2
                elif self.discretization == "lower":
                    # keep the n_bins lower edges: bin k spans [bins[k], bins[k + 1])
                    bins = bins[:-1]
                elif self.discretization == "upper":
                    # keep the n_bins upper edges: bin k spans (bins[k - 1], bins[k]]
                    bins = bins[1:]
                # self.bins is 2D (n_bins, n_columns): bin centers for center, edges otherwise
                self.bins = bins.reshape((self.n_bins, len(df.columns)))
                df = pd.DataFrame(
                    self._discretized_values(df.to_numpy()),
                    index=self.df_index,
                    columns=self.df_colnames,
                )
        return df

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self._fit(df)
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.discretization not in [None, "None"]:
            if self.discretization in [
                "sklearn-quantile",
                "sklearn-uniform",
                "sklearn-kmeans",
            ]:
                df2 = pd.DataFrame(self.kbins_discretizer.transform(df))
                df2.index = df.index
                df2.columns = self.df_colnames
            else:
                df2 = pd.DataFrame(
                    self._discretized_values(df.to_numpy()),
                    index=df.index,
                    columns=self.df_colnames,
                )
        return df2

    def _assign_bin_indices(self, values):
        """Index of the bin each value falls into, per self.discretization.

        Why: lower/upper must use the bin a value falls in, not the nearest edge; nearest-edge
        snapping returns the wrong edge for in-between values. Outputs are clipped to valid bins.
        """
        last_bin = self.n_bins - 1
        values_3d = values[np.newaxis]
        if self.discretization == "center":
            return np.abs(values_3d - self.bins[:, np.newaxis, :]).argmin(axis=0)
        if self.discretization == "lower":
            # edges at or below value; bin k starts at edge k, so subtract one
            edges_at_or_below = np.sum(values_3d >= self.bins[:, np.newaxis, :], axis=0)
            return np.clip(edges_at_or_below - 1, 0, last_bin)
        if self.discretization == "upper":
            # bin k ends at upper edge k, so the bin index is the count of edges strictly below value
            edges_strictly_below = np.sum(
                values_3d > self.bins[:, np.newaxis, :], axis=0
            )
            return np.clip(edges_strictly_below, 0, last_bin)
        raise ValueError(
            f"Discretize discretization {self.discretization} not recognized"
        )

    def _discretized_values(self, values):
        """Map each value (rows x columns numpy array) to its bin's center or edge value."""
        bin_indices = self._assign_bin_indices(values)
        discretized = np.take_along_axis(self.bins, bin_indices, axis=0)
        # Comparisons with NaN assign the first bin; retain missing observations instead.
        return np.where(np.isnan(values), np.nan, discretized)

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """

        if self.discretization in [
            "sklearn-quantile",
            "sklearn-uniform",
            "sklearn-kmeans",
        ]:
            df_index = df.index
            df_colnames = df.columns
            df = df.clip(upper=self.bin_max, lower=self.bin_min, axis=1)
            df = df.astype(int).clip(lower=0, upper=(self.n_bins - 1))
            df = pd.DataFrame(self.kbins_discretizer.inverse_transform(df))
            df.index = df_index
            df.columns = df_colnames
        return df

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self._fit(df)


class CenterLastValue(EmptyTransformer):
    """Scale all data relative to the last value(s) of the series.

    Args:
        rows (int): number of rows to average from most recent data
    """

    def __init__(self, rows: int = 1, **kwargs):
        super().__init__(name="CenterLastValue")
        self.rows = rows

    @staticmethod
    def get_new_params(method: str = "random"):
        choice = random.randint(1, 6)
        return {
            "rows": choice,
        }

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.center = df.tail(self.rows).mean()
        self.center = self.center.replace(0, np.nan)
        if self.center.isnull().any():
            surrogate = df.replace(0, np.nan).median().fillna(1)
            self.center = self.center.fillna(surrogate)
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        df = df / self.center
        return df

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        df = df * self.center
        return df

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)


class ShiftFirstValue(EmptyTransformer):
    """Shift all data relative to the first value(s) of the series.

    Args:
        rows (int): number of rows to average from beginning of data
    """

    def __init__(self, rows: int = 1, **kwargs):
        super().__init__(name="ShiftFirstValue")
        self.rows = rows

    @staticmethod
    def get_new_params(method: str = "random"):
        choice = random.choices([1, 2, 7, 28], [0.2, 0.2, 0.2, 0.2])[0]
        return {
            "rows": choice,
        }

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.center = df.bfill().head(self.rows).mean()
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        df = df - self.center
        return df

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        df = df + self.center
        return df

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)


class ScipyFilter(EmptyTransformer):
    """Irreversible filters from Scipy

    Args:
        method (str): "hilbert", "wiener", "savgol_filter", "butter", "cheby1", "cheby2", "ellip", "bessel",
        method_args (list): passed to filter as appropriate
    """

    def __init__(self, method: str = "hilbert", method_args: list = None, **kwargs):
        super().__init__(name="ScipyFilter")
        self.method = method
        self.method_args = method_args

    def fit(self, df):
        """Fits filter.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self

    def fit_transform(self, df):
        """Fit and Return Detrended DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        if method == "fast":
            method = random.choice(['butter', 'savgol_filter'])
            polyorder = random.choices([1, 2, 3, 4], [0.5, 0.5, 0.25, 0.2])[0]
        else:
            method = random.choices(
                [
                    "hilbert",
                    "wiener",
                    "savgol_filter",
                    "butter",
                    # "cheby1",
                    # "cheby2",
                    # "ellip",
                    # "bessel",
                ],
                [0.1, 0.1, 0.9, 0.9],
                k=1,
            )[0]
            polyorder = random.choice([1, 2, 3, 4])
        # analog_choice = bool(random.randint(0, 1))
        analog_choice = False
        xn = random.randint(1, 99)
        btype = random.choice(["lowpass", "highpass"])  # "bandpass", "bandstop"
        if method in ["wiener", "hilbert"]:
            method_args = None
        elif method == "savgol_filter":
            method_args = {
                'window_length': random.choices([7, 31, 91], [0.4, 0.3, 0.3])[0],
                'polyorder': polyorder,
                'deriv': random.choices([0, 1], [0.8, 0.2])[0],
                'mode': random.choice(['mirror', 'nearest', 'interp']),
            }
        elif method in ["butter"]:
            if btype in ["bandpass", "bandstop"]:
                Wn = [xn / 100, random.randint(1, 99) / 100]
            else:
                Wn = xn / 100 if not analog_choice else xn
            method_args = {
                'N': random.randint(1, 8),
                # 'Wn': Wn,  # cutoff
                'window_size': seasonal_int(small=True),
                'btype': btype,
                'analog': analog_choice,
                'output': 'sos',
            }
        elif method in ["cheby1", "cheby2"]:
            if btype in ["bandpass", "bandstop"]:
                Wn = [xn / 100, random.randint(1, 99) / 100]
            else:
                Wn = xn / 100 if not analog_choice else xn
            method_args = [
                random.randint(1, 5),
                random.randint(1, 10),
                Wn,
                btype,
                analog_choice,
            ]
        elif method in ["ellip"]:
            if btype in ["bandpass", "bandstop"]:
                Wn = [xn / 100, random.randint(1, 99) / 100]
            else:
                Wn = xn / 100 if not analog_choice else xn
            method_args = [
                random.randint(1, 5),
                random.randint(1, 10),
                random.randint(1, 10),
                Wn,
                btype,
                analog_choice,
            ]
        return {
            "method": method,
            "method_args": method_args,
        }

    def transform(self, df):
        """Return detrended data.

        Args:
            df (pandas.DataFrame): input dataframe
        """

        if self.method == "hilbert":
            from scipy.signal import hilbert

            test = pd.DataFrame(
                hilbert(df.values, axis=0), columns=df.columns, index=df.index
            )
            return np.abs(test)
        elif self.method == "wiener":
            from scipy.signal import wiener

            if self.method_args is None:
                mysize = (3, 1)
            else:
                mysize = self.method_args.get("mysize", 3)
                if isinstance(mysize, int):
                    mysize = (mysize, 1)
            filtered = wiener(df.values, mysize=mysize)
            # constant windows give 0/0 in scipy's wiener; raw is exact there
            filtered = np.where(np.isfinite(filtered), filtered, df.values)
            return pd.DataFrame(filtered, columns=df.columns, index=df.index)
        elif self.method == "savgol_filter":
            # args = [5, 2]
            return pd.DataFrame(
                savgol_filter(df.ffill().bfill().values, **self.method_args, axis=0),
                columns=df.columns,
                index=df.index,
            )
        elif self.method == "butter":
            # args = [4, 0.125]
            # [4, 100, 'lowpass'], [1, 0.125, "highpass"]
            if 'window_size' in self.method_args:
                self.method_args['Wn'] = 1 / self.method_args.pop("window_size")
            sos = butter(**self.method_args)
            return pd.DataFrame(
                sosfiltfilt(sos, df.values, axis=0), columns=df.columns, index=df.index
            )
        elif self.method == "cheby1":
            from scipy.signal import cheby1

            # args = [4, 5, 100, 'lowpass', True]
            # args = [10, 1, 15, 'highpass']
            sos = cheby1(*self.method_args, output="sos")
            return pd.DataFrame(
                sosfiltfilt(sos, df.values, axis=0), columns=df.columns, index=df.index
            )
        elif self.method == "cheby2":
            from scipy.signal import cheby2

            sos = cheby2(*self.method_args, output="sos")
            return pd.DataFrame(
                sosfiltfilt(sos, df.values, axis=0), columns=df.columns, index=df.index
            )
        elif self.method == "ellip":
            from scipy.signal import ellip

            sos = ellip(*self.method_args, output="sos")
            return pd.DataFrame(
                sosfiltfilt(sos, df.values, axis=0), columns=df.columns, index=df.index
            )
        elif self.method == "bessel":
            from scipy.signal import bessel

            # args = [4, 100, 'lowpass', True]
            # args = [3, 10, 'highpass']
            sos = bessel(*self.method_args, output="sos")
            return pd.DataFrame(
                sosfiltfilt(sos, df.values, axis=0), columns=df.columns, index=df.index
            )
        else:
            raise ValueError(f"ScipyFilter method {self.method} not found.")

    def inverse_transform(self, df):
        """Return data to original form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df


class EWMAFilter(EmptyTransformer):
    """Irreversible filters of Exponential Weighted Moving Average

    Args:
        span (int): span of exponetial period to convert to alpha
    """

    def __init__(self, span: int = 7, **kwargs):
        super().__init__(name="EWMAFilter")
        self.span = span

    def fit_transform(self, df):
        """Fit and Return Detrended DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self.transform(df)

    def transform(self, df):
        """Return detrended data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df.ewm(span=self.span).mean()

    @staticmethod
    def get_new_params(method: str = "random"):
        if method == "fast":
            choice = random.choice([3, 7, 10, 12, 28])
        else:
            choice = seasonal_int(include_one=False)
        return {"span": choice}


class FastICA(EmptyTransformer):
    """sklearn FastICA for signal decomposition. But need to store columns.

    Args:
        span (int): span of exponetial period to convert to alpha
    """

    def __init__(self, **kwargs):
        super().__init__(name="FastICA")
        self.kwargs = kwargs

    def _fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        from sklearn.decomposition import FastICA

        self.columns = df.columns
        self.index = df.index
        self.transformer = FastICA(**self.kwargs)
        return_df = self.transformer.fit_transform(df)
        return pd.DataFrame(return_df, index=self.index)

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self._fit(df)
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return_df = self.transformer.transform(df)
        return pd.DataFrame(return_df, index=df.index)

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return_df = self.transformer.inverse_transform(df)
        return pd.DataFrame(return_df, index=df.index, columns=self.columns)

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self._fit(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        return {
            "algorithm": random.choice(["parallel", "deflation"]),
            "fun": random.choice(["logcosh", "exp", "cube"]),
            "max_iter": random.choices([100, 250, 500], [0.7, 0.2, 0.1])[0],
            "whiten": random.choices(
                ['unit-variance', 'arbitrary-variance'], [0.9, 0.1]
            )[0],
        }


class PCA(EmptyTransformer):
    """sklearn PCA for signal decomposition. But need to store columns.

    Args:
        span (int): span of exponetial period to convert to alpha
    """

    def __init__(self, **kwargs):
        super().__init__(name="PCA")
        self.kwargs = kwargs

    def _fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        from sklearn.decomposition import PCA

        self.columns = df.columns
        self.index = df.index
        kwargs = dict(self.kwargs)
        n_comp = kwargs.get("n_components")
        if isinstance(n_comp, int) and not isinstance(n_comp, bool):
            kwargs["n_components"] = min(n_comp, min(df.shape))
        self.transformer = PCA(**kwargs)
        return_df = self.transformer.fit_transform(df)
        if isinstance(return_df, pd.DataFrame):
            if return_df.shape[1] == len(self.columns):
                return_df.columns = self.columns
            return return_df
        else:
            if return_df.shape[1] == len(self.columns):
                return pd.DataFrame(return_df, index=self.index, columns=self.columns)
            else:
                return pd.DataFrame(return_df, index=self.index).rename(
                    columns=lambda x: "pca_" + str(x)
                )

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self._fit(df)
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return_df = self.transformer.transform(df)
        if isinstance(return_df, pd.DataFrame):
            if return_df.shape[1] == len(self.columns):
                return_df.columns = self.columns
            return return_df
        else:
            # new dates at predict time: take the index of the input, not the training index
            if return_df.shape[1] == len(self.columns):
                return pd.DataFrame(return_df, index=df.index, columns=self.columns)
            else:
                return pd.DataFrame(return_df, index=df.index).rename(
                    columns=lambda x: "pca_" + str(x)
                )

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return_df = self.transformer.inverse_transform(df)
        if isinstance(return_df, pd.DataFrame):
            return_df.columns = self.columns
            return return_df
        else:
            return pd.DataFrame(return_df, index=df.index, columns=self.columns)

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self._fit(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        return {
            "whiten": random.choices([True, False], [0.2, 0.8])[0],
            "n_components": random.choices(
                [None, 4, 10, 24, 100, 0.3], [0.8, 0.05, 0.1, 0.05, 0.1, 0.05]
            )[0],
        }


class MeanDifference(EmptyTransformer):
    """Difference from lag n value, but differenced by mean of all series.
    inverse_transform can only be applied to the original series, or an immediately following forecast

    Args:
        lag (int): number of periods to shift (not implemented, default = 1)
    """

    def __init__(self, **kwargs):
        super().__init__(name="MeanDifference")
        self.lag = 1
        self.beta = 1

    def fit(self, df):
        """Fit.
        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.means = df.mean(axis=1)

        self.last_values = self.means.iloc[-self.lag]
        self.first_values = self.means.iloc[self.lag - 1]
        return self

    def transform(self, df):
        """Return differenced data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return (df - df.mean(axis=1).shift(self.lag).values[..., None]).bfill()

    def fit_transform(self, df):
        """Fits and Returns Magical DataFrame
        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return (df - self.means.shift(self.lag).values[..., None]).bfill()

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Returns data to original *or* forecast form

        Args:
            df (pandas.DataFrame): input dataframe
            trans_method (str): whether to inverse on original data, or on a following sequence
                - 'original' return original data to original numbers
                - 'forecast' inverse the transform on a dataset immediately following the original
        """
        lag = self.lag
        # add last values, group by lag, cumsum
        if trans_method == "original":
            return df + self.means.shift(lag).values[..., None]
        else:
            last_vals = self.last_values
            for indx in range(df.shape[0]):
                df.iloc[indx] = df.iloc[indx] + last_vals
                last_vals = df.iloc[indx].mean()
            if df.isnull().values.any():
                raise ValueError("NaN in MeanDifference.inverse_transform")
            return df


class CointegrationTransformer(EmptyTransformer):
    """Fast Cointegration Transformer using Residualized CCA/RRR with SVD and light shrinkage.

    This transformer is designed for maximum speed and memory efficiency, with graceful error handling.
    It expands the number of output columns by creating cointegrated combinations of the input series.

    Args:
        n_components (int): Number of cointegration vectors to use. If None, uses min(n_series, max_components)
        max_components (int): Maximum number of components to extract
        shrinkage (float): Regularization parameter for numerical stability (0.0 to 1.0)
        method (str): Cointegration method - 'cca' for Canonical Correlation Analysis, 'rrr' for Reduced Rank Regression
        min_periods (int): Minimum number of observations required
        chunk_size (int): Process data in chunks for memory efficiency
    """

    def __init__(
        self,
        n_components=None,
        max_components=10,
        shrinkage=1e-4,
        method='cca',
        min_periods=20,
        chunk_size=10000,
        **kwargs,
    ):
        super().__init__(name="CointegrationTransformer")
        self.n_components = n_components
        self.max_components = max_components
        self.shrinkage = shrinkage
        self.method = method
        self.min_periods = min_periods
        self.chunk_size = chunk_size
        self.components_ = None
        self.mean_ = None
        self.original_columns = None
        self.n_features_out_ = None
        self.failed_fit = False

    def _safe_svd(self, X, n_components=None):
        """Perform SVD with error handling and memory management."""
        try:
            # Use economic SVD for large matrices
            full_matrices = False if X.shape[0] > X.shape[1] else True
            U, s, Vt = np.linalg.svd(X, full_matrices=full_matrices)

            # Apply light shrinkage to singular values for stability
            s_shrunk = s / (s + self.shrinkage * s.max())

            if n_components is not None:
                n_comp = min(n_components, len(s_shrunk))
                return U[:, :n_comp], s_shrunk[:n_comp], Vt[:n_comp, :]
            else:
                return U, s_shrunk, Vt

        except (np.linalg.LinAlgError, MemoryError) as e:
            return None, None, None

    def _compute_cointegration_cca(self, X):
        """Compute cointegration vectors using Canonical Correlation Analysis."""
        try:
            n_obs, n_vars = X.shape

            # Center the data
            X_centered = X - self.mean_

            # Create first differences for CCA
            dX = np.diff(X_centered, axis=0)
            X_lag = X_centered[:-1, :]

            # Compute cross-covariance matrices with regularization
            reg = self.shrinkage * np.trace(np.cov(dX.T)) / n_vars

            C00 = np.cov(dX.T) + reg * np.eye(n_vars)
            C11 = np.cov(X_lag.T) + reg * np.eye(n_vars)
            C01 = np.cov(dX.T, X_lag.T)[:n_vars, n_vars:]

            # Solve generalized eigenvalue problem using SVD for stability
            try:
                # Use Cholesky decomposition when possible
                L0 = np.linalg.cholesky(C00)
                L1 = np.linalg.cholesky(C11)

                # Transform to standard form
                A = np.linalg.solve(L1, C01.T)
                A = np.linalg.solve(L0, A.T).T

                # SVD of the transformed matrix
                U, s, Vt = self._safe_svd(A, self.n_components)
                if U is None:
                    return None

                # Whitened lag space z = L1^-1 x, so original-space weights are
                # L1^-T u; was solve(L1, U.T), a shape error that failed every CCA fit
                components = np.linalg.solve(L1.T, U).T

            except np.linalg.LinAlgError:
                # Fallback to regularized pseudoinverse
                try:
                    C00_inv = np.linalg.pinv(C00)
                    C11_inv = np.linalg.pinv(C11)

                    # Compute the matrix for eigendecomposition
                    M = C01 @ C11_inv @ C01.T @ C00_inv
                    eigenvals, eigenvecs = np.linalg.eigh(M)

                    # Sort by eigenvalues
                    idx = np.argsort(eigenvals)[::-1]
                    components = eigenvecs[:, idx[: self.n_components]].T

                except:
                    return None

            return components

        except Exception as e:
            return None

    def _compute_cointegration_rrr(self, X):
        """Compute cointegration vectors using Reduced Rank Regression."""
        try:
            n_obs, n_vars = X.shape

            # Center the data
            X_centered = X - self.mean_

            # Create regression setup: Y = X[1:], X = X[:-1]
            Y = X_centered[1:, :]
            X_reg = X_centered[:-1, :]

            # Add regularization
            reg = self.shrinkage * np.trace(np.cov(Y.T)) / n_vars

            # Compute covariance matrices
            Sigma_XX = np.cov(X_reg.T) + reg * np.eye(n_vars)
            Sigma_YX = np.cov(Y.T, X_reg.T)[:n_vars, n_vars:]
            Sigma_YY = np.cov(Y.T) + reg * np.eye(n_vars)

            # Reduced rank regression via SVD
            try:
                Sigma_XX_inv_sqrt = np.linalg.inv(np.linalg.cholesky(Sigma_XX))
                Sigma_YY_inv_sqrt = np.linalg.inv(np.linalg.cholesky(Sigma_YY))

                # Transform the cross-covariance matrix
                M = Sigma_YY_inv_sqrt @ Sigma_YX @ Sigma_XX_inv_sqrt

                # SVD decomposition
                U, s, Vt = self._safe_svd(M, self.n_components)
                if U is None:
                    return None

                # Transform back to get cointegration vectors
                components = Vt @ Sigma_XX_inv_sqrt

            except np.linalg.LinAlgError:
                # Fallback using pseudoinverse
                try:
                    Sigma_XX_pinv = np.linalg.pinv(Sigma_XX)
                    M = Sigma_YX @ Sigma_XX_pinv

                    U, s, Vt = self._safe_svd(M, self.n_components)
                    if U is None:
                        return None

                    components = Vt

                except:
                    return None

            return components

        except Exception as e:
            return None

    def fit(self, df):
        """Fit the cointegration transformer.

        Args:
            df (pandas.DataFrame): Input dataframe with time series data
        """
        # a refit starts clean: a failure from an earlier fit must not stick
        self.failed_fit = False
        self.components_ = None
        try:
            # Input validation
            if df.shape[1] < 2:
                self.failed_fit = True
                return self

            if df.shape[0] < self.min_periods:
                self.failed_fit = True
                return self

            # Remove any infinite or extremely large values
            df_clean = df.replace([np.inf, -np.inf], np.nan)
            if df_clean.isnull().all().any():
                self.failed_fit = True
                return self

            # Store metadata
            self.original_columns = df.columns

            # Determine number of components
            n_vars = df.shape[1]
            if self.n_components is None:
                self.n_components = min(n_vars, self.max_components)
            else:
                self.n_components = min(self.n_components, n_vars, self.max_components)

            self.n_features_out_ = self.n_components

            # Compute mean for centering (use robust estimation for large datasets)
            if df.shape[0] > self.chunk_size:
                # Process in chunks for memory efficiency
                chunk_means = []
                chunk_sizes = []
                for i in range(0, df.shape[0], self.chunk_size):
                    chunk = df_clean.iloc[i : i + self.chunk_size]
                    chunk_mean = chunk.mean()
                    chunk_size = len(chunk)
                    chunk_means.append(chunk_mean * chunk_size)
                    chunk_sizes.append(chunk_size)

                # Weighted average across chunks
                total_size = sum(chunk_sizes)
                self.mean_ = sum(chunk_means) / total_size
            else:
                self.mean_ = df_clean.mean()

            self.mean_ = self.mean_.values

            # Compute cointegration vectors
            if self.method.lower() == 'cca':
                components = self._compute_cointegration_cca(df_clean.values)
            elif self.method.lower() == 'rrr':
                components = self._compute_cointegration_rrr(df_clean.values)
            else:
                components = self._compute_cointegration_cca(df_clean.values)

            if components is None:
                self.failed_fit = True
                return self
            else:
                self.components_ = components

            # Ensure components have the right shape
            if self.components_.shape[0] != self.n_components:
                self.components_ = self.components_[: self.n_components, :]

            if self.components_.shape[1] != n_vars:
                self.failed_fit = True
                return self

            return self

        except Exception as e:
            # Graceful failure - set failed flag
            self.failed_fit = True
            return self

    def transform(self, df):
        """Transform the data using cointegration vectors.

        Args:
            df (pandas.DataFrame): Input dataframe to transform

        Returns:
            pandas.DataFrame: Transformed dataframe with cointegration features
        """
        try:
            if self.failed_fit or self.components_ is None:
                # identity, matching inverse_transform: truncating columns here made
                # the pipeline return fewer series than requested
                return df.copy()

            # Center the data
            X_centered = df.values - self.mean_

            # Apply cointegration transformation
            transformed = X_centered @ self.components_.T

            # Create column names
            col_names = [f"coint_{i}" for i in range(self.n_components)]

            return pd.DataFrame(transformed, index=df.index, columns=col_names)

        except Exception as e:
            raise ValueError(
                f"CointegrationTransformer.transform failed after fit: {repr(e)}"
            ) from e

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Inverse transform from cointegration space back to original space.

        Args:
            df (pandas.DataFrame): Transformed dataframe to inverse transform
            trans_method (str): Not used, kept for compatibility

        Returns:
            pandas.DataFrame: DataFrame in original feature space
        """
        try:
            if self.failed_fit or self.components_ is None:
                # Return data as-is if fit failed
                return df

            # Use pseudoinverse for numerical stability
            try:
                components_pinv = np.linalg.pinv(self.components_)
            except:
                # Fallback to least squares
                components_pinv = np.linalg.lstsq(
                    self.components_.T, np.eye(self.components_.shape[0]), rcond=None
                )[0].T

            # Transform back to original space
            X_reconstructed = df.values @ components_pinv.T

            # Add back the mean
            X_reconstructed += self.mean_

            return pd.DataFrame(
                X_reconstructed, index=df.index, columns=self.original_columns
            )

        except Exception as e:
            # Graceful fallback - return input as-is
            return df

    def fit_transform(self, df):
        """Fit and transform the data.

        Args:
            df (pandas.DataFrame): Input dataframe

        Returns:
            pandas.DataFrame: Transformed dataframe
        """
        self.fit(df)
        try:
            return self.transform(df)
        except ValueError:
            # identity on failure, so the series count is preserved end to end; the
            # flag makes inverse_transform an identity too
            self.failed_fit = True
            return df.copy()

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters for the transformer."""
        import random

        params = {
            "n_components": random.choice([None, 2, 3, 5, 8]),
            "max_components": random.choice([5, 10, 15, 20]),
            "shrinkage": random.choice([1e-6, 1e-5, 1e-4, 1e-3, 1e-2]),
            "method": random.choice(["cca", "rrr"]),
            "min_periods": random.choice([10, 15, 20, 30]),
        }

        return params


class BTCD(EmptyTransformer):
    """Box and Tiao Canonical Decomposition."""

    def __init__(
        self,
        regression_model: dict = {
            "model": "LinearRegression",
            "model_params": {},
        },
        max_lags: int = 1,
        name: str = "BTCD",
        **kwargs,
    ):
        self.name = name
        self.regression_model = regression_model
        self.max_lags = max_lags

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if df.shape[1] < 2:
            raise ValueError("BTCD only works on multivarate series")

        self.components_ = btcd_decompose(
            df.values,
            retrieve_regressor(
                regression_model=self.regression_model,
                verbose=0,
                verbose_bool=False,
                random_seed=2020,
                multioutput=False,
            ),
            self.max_lags,
        )
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return pd.DataFrame(
            np.matmul(self.components_, (df.values).T).T,
            index=df.index,
            columns=df.columns,
        ).astype(float)

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original space.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return pd.DataFrame(
            # np.linalg.lstsq(self.components_, df.T)[0].T,
            np.linalg.solve(self.components_, df.T).T,
            index=df.index,
            columns=df.columns,
        ).astype(float)

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self.fit(df).transform(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters"""
        if method == "deep":
            choice = generate_regressor_params(
                model_dict={
                    "ElasticNet": 0.05,
                    "DecisionTree": 0.05,
                    "LinearRegression": 0.9,
                }
            )
        else:
            choice1 = random.choice(["LinearRegression", "FastRidge"])
            choice = {
                "model": choice1,
                "model_params": {},
            }
        return {"regression_model": choice, "max_lags": random.choice([1, 2])}


class AlignLastValue(EmptyTransformer):
    """Shift all data relative to the last value(s) of the series.

    Args:
        rows (int): number of rows to average as last record
        lag (int): use last value as this lag back, 1 is no shift, 2 is lag one from end, ie second to last
        method (str): 'additive', 'multiplicative'
        strength (float): softening parameter [0, 1], 1.0 for full difference
        threshold (float): if below this threshold then the shift is not applied
        mean_type (str): "arithmetic" or "geometric" - type of mean to compute for centering
    """

    def __init__(
        self,
        rows: int = 1,
        lag: int = 1,
        method: str = "additive",
        strength: float = 1.0,
        first_value_only: bool = False,
        threshold: int = None,
        threshold_method: str = "max",
        mean_type: str = "arithmetic",
        **kwargs,
    ):
        super().__init__(name="AlignLastValue")
        self.rows = rows
        self.lag = lag
        self.method = method
        self.strength = strength
        self.first_value_only = first_value_only
        self.adjustment = None
        self.threshold = threshold
        self.threshold_method = threshold_method
        self.mean_type = mean_type

    @staticmethod
    def get_new_params(method: str = "random"):
        return {
            "rows": random.choices(
                [1, 2, 4, 7, 24, 84, 168], [0.83, 0.02, 0.05, 0.1, 0.01, 0.05, 0.05]
            )[0],
            "lag": random.choices(
                [1, 2, 7, 28, 84, 168], [0.8, 0.05, 0.1, 0.05, 0.05, 0.01]
            )[0],
            "method": random.choices(["additive", "multiplicative"], [0.9, 0.1])[0],
            "strength": random.choices(
                [1.0, 0.9, 0.7, 0.5, 0.2], [0.8, 0.05, 0.05, 0.05, 0.05]
            )[0],
            'first_value_only': random.choices([True, False], [0.1, 0.9])[0],
            "threshold": random.choices([None, 1, 3, 10], [0.8, 0.9, 0.2, 0.9])[0],
            "threshold_method": random.choices(['max', 'mean'], [0.5, 0.5])[0],
            "mean_type": random.choices(["arithmetic", "geometric"], [0.95, 0.05])[0],
        }

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.rows is None:
            self.rows = df.shape[0]
        # fill NaN if present (up to a limit for slight speedup)
        if np.isnan(np.sum(np.array(df)[-50:])):
            self.center = self.find_centerpoint(
                df.ffill(axis=0), self.rows, self.lag, self.mean_type
            )
        else:
            self.center = self.find_centerpoint(df, self.rows, self.lag, self.mean_type)
        if self.threshold is not None:
            if self.method == "multiplicative":
                if self.threshold_method == "max":
                    self.threshold = df.iloc[-self.threshold :].pct_change().abs().max()
                else:
                    self.threshold = df.pct_change().abs().mean() * self.threshold
            else:
                if self.threshold_method == "max":
                    self.threshold = df.iloc[-self.threshold :].diff().abs().max()
                else:
                    self.threshold = df.diff().abs().mean() * self.threshold
        return self

    @staticmethod
    def find_centerpoint(df, rows, lag, mean_type="arithmetic"):
        # a lag longer than the history indexes off the front of the frame
        lag = min(lag, df.shape[0])
        if rows <= 1:
            if lag > 1:
                center = df.iloc[-lag, :]
            else:
                center = df.iloc[-1, :]
        else:
            if lag > 1:
                df_slice = df.iloc[-(lag + rows - 1) : -(lag - 1), :]
            else:
                df_slice = df.tail(rows)

            if mean_type == "geometric":
                # Vectorized geometric mean
                df_pos = df_slice.copy()
                df_pos[df_pos <= 0] = np.nan
                with np.errstate(divide='ignore', invalid='ignore'):
                    log_vals = np.log(df_pos)
                    center = np.exp(np.nanmean(log_vals, axis=0))
                # Fallback to arithmetic mean for columns with all non-positive values
                center = pd.Series(center, index=df.columns)
                nan_mask = center.isna()
                if nan_mask.any():
                    center[nan_mask] = df_slice.loc[:, nan_mask].mean(axis=0)
            else:
                center = df_slice.mean()
        return center

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df

    def inverse_transform(self, df, trans_method: str = "forecast", adjustment=None):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
            adjustment (float): size of shift, utilized for adjusting the upper and lower bounds to match point forecast
        """
        # adjustment passing is how the upper/lower bounds get the same shift as the point forecast
        if self.adjustment is not None:
            self.adjustment = adjustment
        if trans_method == "original":
            return df
        else:
            if self.first_value_only:
                if self.method == "multiplicative":
                    if self.adjustment is None:
                        self.adjustment = (
                            1
                            + ((self.center / df.iloc[0].replace(0, 1)) - 1)
                            * self.strength
                        )
                    return pd.concat(
                        [
                            df.iloc[0:1] * self.adjustment,
                            df.iloc[1:],
                        ],
                        axis=0,
                    )
                else:
                    if self.adjustment is None:
                        self.adjustment = self.strength * (self.center - df.iloc[0])
                    return pd.concat(
                        [
                            df.iloc[0:1] + self.adjustment,
                            df.iloc[1:],
                        ],
                        axis=0,
                    )
            else:
                if self.method == "multiplicative":
                    if self.adjustment is None:
                        self.adjustment = (
                            1
                            + ((self.center / df.iloc[0].replace(0, 1)) - 1)
                            * self.strength
                        )
                    if self.threshold is not None:
                        return df.where(
                            self.adjustment.abs() <= self.threshold,
                            df * self.adjustment,
                        )
                    else:
                        return df * self.adjustment
                else:
                    if self.adjustment is None:
                        self.adjustment = self.strength * (self.center - df.iloc[0])
                    if self.threshold is not None:
                        return df.where(
                            self.adjustment.abs() <= self.threshold,
                            df + self.adjustment,
                        )
                    else:
                        return df + self.adjustment

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)


class AnomalyRemoval(EmptyTransformer):
    def __init__(
        self,
        output="multivariate",
        method="zscore",
        transform_dict={  # also  suggest DifferencedTransformer
            "transformations": {0: "DatepartRegression"},
            "transformation_params": {
                0: {
                    "datepart_method": "simple_3",
                    "regression_model": {
                        "model": "ElasticNet",
                        "model_params": {},
                    },
                }
            },
        },
        method_params={},
        fillna=None,
        isolated_only=False,
        on_inverse=False,
        holiday_dates=None,
        holiday_proximity_days=2,
        holiday_override_strength=1.5,
        two_pass=False,
        liberal_alpha_multiplier=10.0,
        n_jobs=1,
    ):
        """Detect anomalies on a historic dataset. No inverse_transform available.

        Args:
            output (str): 'multivariate' (each series unique outliers), or 'univariate' (all series together for one outlier flag per timestamp)
            method (str): method choosen, from sklearn, AutoTS, and basic stats. Use `.get_new_params()` to see potential models
            transform_dict (dict): option but helpful, often datepart, differencing, or other standard AutoTS transformer params
            method_params (dict): parameters specific to the method, use `.get_new_params()` to see potential models
            fillna (str): how to fill anomaly values removed
            isolated_only (bool): if True, only removal standalone anomalies
            holiday_dates (set, dict or None): Known holiday dates, or
                {series: {holiday_name: dates}} for per-series annual comparisons.
                Named holidays retain anomalies with fewer than two other peer years.
            holiday_proximity_days (int): +/- day window around holiday dates.
            holiday_override_strength (float or None): anomalies this many times
                stronger than the other flagged points in the holiday windows
                survive suppression. None restores unconditional suppression.
                Named input compares the same holiday and day offset in other years;
                exceptional residual magnitudes also survive because rolling scores
                can hide amplitude differences. Flat dates retain pooled comparisons.
            two_pass (bool): if True, run liberal candidate detection then local validation.
            liberal_alpha_multiplier (float): alpha multiplier for first-pass detection.
            n_jobs (int): multiprocessing jobs, used by some methods
        """
        super().__init__(name="AnomalyRemoval")
        self.output = output
        self.method = method
        self.transform_dict = transform_dict
        self.method_params = method_params
        self.n_jobs = n_jobs
        self.fillna = fillna
        self.isolated_only = isolated_only
        self.anomaly_classifier = None
        self.on_inverse = on_inverse
        self.holiday_dates = holiday_dates
        self.holiday_proximity_days = holiday_proximity_days
        self.holiday_override_strength = holiday_override_strength
        self.two_pass = two_pass
        self.liberal_alpha_multiplier = liberal_alpha_multiplier

    def fit(self, df):
        """All will return -1 for anomalies.

        Args:
            df (pd.DataFrame): pandas wide-style data
        Returns:
            pd.DataFrame (classifications, -1 = outlier, 1 = not outlier), pd.DataFrame s(scores)
        """
        self.df_anomaly = df.copy()
        if self.transform_dict is not None:
            model = GeneralTransformer(**self.transform_dict)
            self.df_anomaly = model.fit_transform(self.df_anomaly)

        if self.two_pass:
            self._fit_two_pass(df)
        else:
            self.anomalies, self.scores = detect_anomalies(
                self.df_anomaly,
                output=self.output,
                method=self.method,
                transform_dict=self.transform_dict,
                method_params=self.method_params,
                n_jobs=self.n_jobs,
            )
        if self.isolated_only:
            # replace all anomalies (-1) except those which are isolated (1 before and after)
            mask_minus_one = self.anomalies == -1
            mask_prev_one = self.anomalies.shift(1) == 1
            mask_next_one = self.anomalies.shift(-1) == 1
            mask_replace = mask_minus_one & ~(mask_prev_one & mask_next_one)
            self.anomalies[mask_replace] = 1

        if self.holiday_dates is not None:
            self._filter_holiday_proximate_anomalies(
                observed=df.notna() if isinstance(self.holiday_dates, Mapping) else None
            )

        return self

    def _filter_holiday_proximate_anomalies(self, observed=None):
        """Clear anomaly flags that occur near known holiday dates.

        Holiday-driven spikes are expected behaviour, not anomalies, so flags in
        the proximity window are cleared. An unconditional clear also discards
        genuine anomalies that merely happen to land on a holiday, which is the
        opposite of what users want from the strongest events. Points that are
        ``holiday_override_strength`` times stronger than the other flagged
        points in the holiday windows are therefore kept.
        """
        if isinstance(self.holiday_dates, Mapping):
            if observed is None:
                observed = self.df_anomaly.notna()
            suppress = named_holiday_suppression_mask(
                self.anomalies,
                self._normalized_strengths(),
                observed,
                self.holiday_dates,
                self.holiday_proximity_days,
                self.holiday_override_strength,
                shared=self.output == 'univariate',
                residuals=self.df_anomaly,
            )
            self.anomalies = self.anomalies.mask(suppress & self.anomalies.eq(-1), 1)
            return
        holiday_set = {pd.Timestamp(d) for d in self.holiday_dates}
        if not holiday_set:
            return
        prox_days = int(max(0, self.holiday_proximity_days))

        # Build the suppression mask over the index once rather than testing
        # every (date, holiday) pair for every column.
        index = self.anomalies.index
        near_holiday = np.zeros(len(index), dtype=bool)
        index_positions = pd.Series(np.arange(len(index)), index=index)
        for holiday in holiday_set:
            for offset in range(-prox_days, prox_days + 1):
                position = index_positions.get(holiday + pd.Timedelta(days=offset))
                if position is not None:
                    near_holiday[position] = True
        if not near_holiday.any():
            return

        suppress = pd.DataFrame(
            np.repeat(near_holiday[:, None], self.anomalies.shape[1], axis=1),
            index=index,
            columns=self.anomalies.columns,
        )

        override = self.holiday_override_strength
        if override is not None and getattr(self, 'scores', None) is not None:
            strengths = self._normalized_strengths()
            if strengths is not None:
                strengths = strengths.reindex(
                    index=index, columns=self.anomalies.columns
                )
                flagged_near = suppress & (self.anomalies == -1)
                # Compare each candidate against its peers - the other flagged
                # points in the holiday window - rather than an absolute cut.
                # A recurring holiday spike is large every year, so it never
                # stands out from its peers and stays suppressed, while a day
                # that is extreme even by holiday standards survives.
                peer = strengths.where(flagged_near).median()
                reference = peer.fillna(1.0).clip(lower=1.0) * float(override)
                keep = strengths.ge(reference, axis=1)
                suppress = suppress & ~keep.fillna(False)

        self.anomalies = self.anomalies.mask(suppress & (self.anomalies == -1), 1)

    def _normalized_strengths(self):
        """Uniform higher-is-stronger anomaly scores, or None if unavailable."""
        scores = getattr(self, 'scores', None)
        if scores is None or getattr(scores, 'empty', True):
            return None
        try:
            strengths = anomaly_scores_to_strength(
                scores, self.method, self.method_params, self.anomalies
            )
        except Exception:
            return None
        if isinstance(strengths, pd.Series):
            strengths = strengths.to_frame()
        if not isinstance(strengths, pd.DataFrame) or strengths.empty:
            return None
        if strengths.shape[1] == 1 and self.anomalies.shape[1] > 1:
            # univariate scoring: one shared column applies to every series
            strengths = pd.DataFrame(
                np.repeat(strengths.to_numpy(), self.anomalies.shape[1], axis=1),
                index=strengths.index,
                columns=self.anomalies.columns,
            )
        return strengths

    def _fit_two_pass(self, df):
        """Liberal first-pass anomaly detection followed by local noise validation."""
        import copy as _copy

        liberal_params = _copy.deepcopy(self.method_params)
        # only the distribution based methods take alpha; the sklearn detectors
        # (EE, IsolationForest, LOF...) reject it as an unexpected kwarg
        if "alpha" in liberal_params:
            liberal_params["alpha"] = min(
                liberal_params["alpha"] * self.liberal_alpha_multiplier, 0.1
            )

        liberal_anomalies, liberal_scores = detect_anomalies(
            self.df_anomaly,
            output=self.output,
            method=self.method,
            transform_dict=self.transform_dict,
            method_params=liberal_params,
            n_jobs=self.n_jobs,
        )
        self.scores = liberal_scores
        self.anomalies = self._validate_anomaly_candidates(df, liberal_anomalies)

    def _validate_anomaly_candidates(self, df, candidates):
        """Validate candidate anomalies against local rolling noise estimates."""
        validated = candidates.copy()
        for col in df.columns:
            if col not in validated.columns:
                continue
            col_values = df[col].to_numpy(dtype=float)
            for idx in range(len(df)):
                if candidates[col].iloc[idx] != -1:
                    continue
                start = max(0, idx - 30)
                window = col_values[start:idx]
                if len(window) > 5:
                    local_std = float(np.nanstd(window))
                    local_median = float(np.nanmedian(window))
                else:
                    local_std = float(np.nanstd(col_values))
                    local_median = float(np.nanmedian(col_values))
                local_std = max(local_std, 1e-9)
                magnitude = abs(col_values[idx] - local_median)
                if magnitude < 2.5 * local_std:
                    validated.at[validated.index[idx], col] = 1
        return validated

    def transform(self, df):
        anomaly_mask = self.anomalies == -1
        if anomaly_mask.shape[1] == 1 and not anomaly_mask.columns.equals(df.columns):
            # univariate output is one shared flag column; label alignment would
            # otherwise match no data columns and silently remove nothing
            anomaly_mask = pd.DataFrame(
                np.repeat(anomaly_mask.to_numpy(), df.shape[1], axis=1),
                index=anomaly_mask.index,
                columns=df.columns,
            )
        anomaly_mask = anomaly_mask.reindex(
            index=df.index, columns=df.columns, fill_value=False
        )
        if self.fillna is not None:
            # Set anomalies to NaN, then fill them
            df2 = df.mask(anomaly_mask)
            df2 = FillNA(df2, method=self.fillna, window=10)
        else:
            # No fill method: anomalies are left as NaN
            df2 = df.mask(anomaly_mask)
        return df2

    def fit_transform(self, df):
        self.fit(df)
        return self.transform(df)

    def fit_anomaly_classifier(self):
        """Fit a model to predict if a score is an anomaly."""
        self.anomaly_classifier, self.score_categories = fit_anomaly_classifier(
            self.anomalies, self.scores
        )

    def score_to_anomaly(self, scores):
        """A DecisionTree model, used as models are nonstandard (and nonparametric)."""
        if self.anomaly_classifier is None:
            self.fit_anomaly_classifier()
        return score_to_anomaly(scores, self.anomaly_classifier, self.score_categories)

    def inverse_transform(self, df, trans_method: str = "forecast"):
        if self.on_inverse:
            return self.fit_transform(df)
        else:
            return df

    @staticmethod
    def get_new_params(method="random"):
        method_choice, method_params, transform_dict = anomaly_new_params(method=method)
        if transform_dict == "random":
            transform_dict = RandomTransform(
                transformer_list="scalable",
                transformer_max_depth=2,
                exclude_fillna=['fake_date'],
            )

        return {
            "method": method_choice,
            "method_params": method_params,
            "fillna": random.choices(
                [
                    None,
                    "ffill",
                    "mean",
                    "rolling_mean_24",
                    "linear",
                    "seasonal_linear_window_3",
                ],
                [0.01, 0.44, 0.1, 0.3, 0.15, 0.01],
            )[0],
            "transform_dict": transform_dict,
            "isolated_only": random.choices([True, False], [0.2, 0.8])[0],
            "on_inverse": random.choices([True, False], [0.05, 0.95])[0],
        }


class HolidayTransformer(EmptyTransformer):
    def __init__(
        self,
        anomaly_detector_params={},
        threshold=0.8,
        min_occurrences=2,
        splash_threshold=0.65,
        use_dayofmonth_holidays=True,
        use_wkdom_holidays=True,
        use_wkdeom_holidays=True,
        use_lunar_holidays=True,
        use_lunar_weekday=False,
        use_islamic_holidays=False,
        use_hebrew_holidays=False,
        use_hindu_holidays=False,
        remove_excess_anomalies=True,
        impact=None,
        regression_params=None,
        n_jobs: int = 1,
        output="multivariate",  # really can only be this for preprocessing
        verbose: int = 1,
    ):
        """Detect anomalies, then mark as holidays (events, festivals, etc) any that reoccur to a calendar.

        Args:
            anomaly_detector_params (dict): anomaly detection params passed to detector class
            threshold (float): percent of date occurrences that must be anomalous (0 - 1)
            splash_threshold (float): None, or % required, avg of nearest 2 neighbors to point
            use* (bool): whether to use these calendars for holiday detection
        """
        super().__init__(name="HolidayTransformer")
        self.anomaly_detector_params = anomaly_detector_params
        self.threshold = threshold
        self.min_occurrences = min_occurrences
        self.splash_threshold = splash_threshold
        self.use_dayofmonth_holidays = use_dayofmonth_holidays
        self.use_wkdom_holidays = use_wkdom_holidays
        self.use_wkdeom_holidays = use_wkdeom_holidays
        self.use_lunar_holidays = use_lunar_holidays
        self.use_lunar_weekday = use_lunar_weekday
        self.use_islamic_holidays = use_islamic_holidays
        self.use_hebrew_holidays = use_hebrew_holidays
        self.use_hindu_holidays = use_hindu_holidays
        self.output = output
        self.anomaly_model = AnomalyRemoval(
            output=output, **self.anomaly_detector_params, n_jobs=n_jobs
        )
        self.remove_excess_anomalies = remove_excess_anomalies
        self.fillna = anomaly_detector_params.get("fillna", None)
        self.impact = impact
        self.regression_params = regression_params
        self.n_jobs = n_jobs
        self.holiday_count = 0
        self.df_cols = None
        self.verbose = verbose

    def dates_to_holidays(
        self, dates, style="flag", holiday_impacts=False, max_features=365
    ):
        """Convert dates to holidays.

        Args:
            dates (pd.DatetimeIndex): list of dates
            style (str): option for how to return information

                - "long" - return date, name, series for all holidays in a long style dataframe
                - "impact" - returns dates, series with values of sum of impacts (if given) or joined string of holiday names
                - 'flag' - return dates, holidays flag, (is not 0-1 but rather sum of input series impacted for that holiday and day)
                - 'prophet' - return format required for prophet. Will need to be filtered on `series` for multivariate case
                - 'series_flag' - dates, series 0/1 for if holiday occurred in any calendar
        """
        if self.df_cols is None:
            return ValueError("HolidayTransformer has not yet been .fit()")
        return dates_to_holidays(
            dates,
            self.df_cols,
            style=style,
            holiday_impacts=holiday_impacts,
            day_holidays=self.day_holidays,
            wkdom_holidays=self.wkdom_holidays,
            wkdeom_holidays=self.wkdeom_holidays,
            lunar_holidays=self.lunar_holidays,
            lunar_weekday=self.lunar_weekday,
            islamic_holidays=self.islamic_holidays,
            hebrew_holidays=self.hebrew_holidays,
            hindu_holidays=self.hindu_holidays,
            max_features=max_features,
        )

    def fit(self, df):
        """Run holiday detection. Input wide-style pandas time series."""
        self.anomaly_model.fit(df)
        if np.min(self.anomaly_model.anomalies.values) != -1:
            if self.verbose > 1:
                print("HolidayTransformer: no anomalies detected.")
        (
            self.day_holidays,
            self.wkdom_holidays,
            self.wkdeom_holidays,
            self.lunar_holidays,
            self.lunar_weekday,
            self.islamic_holidays,
            self.hebrew_holidays,
            self.hindu_holidays,
        ) = anomaly_df_to_holidays(
            self.anomaly_model.anomalies,
            splash_threshold=self.splash_threshold,
            threshold=self.threshold,
            actuals=df if self.output != "univariate" else None,
            anomaly_scores=(
                self.anomaly_model.scores if self.output != "univariate" else None
            ),
            # actuals=df,
            # anomaly_scores=self.anomaly_model.scores,
            use_dayofmonth_holidays=self.use_dayofmonth_holidays,
            use_wkdom_holidays=self.use_wkdom_holidays,
            use_wkdeom_holidays=self.use_wkdeom_holidays,
            use_lunar_holidays=self.use_lunar_holidays,
            use_lunar_weekday=self.use_lunar_weekday,
            use_islamic_holidays=self.use_islamic_holidays,
            use_hebrew_holidays=self.use_hebrew_holidays,
            use_hindu_holidays=self.use_hindu_holidays,
        )
        self.df_cols = df.columns
        return self

    def transform(self, df):
        if self.remove_excess_anomalies:
            holidays = self.dates_to_holidays(df.index, style='series_flag')
            df2 = df[~((self.anomaly_model.anomalies == -1) & (holidays != 1))]
            self.holiday_count = np.count_nonzero(holidays)
        else:
            df2 = df.copy()

        if self.fillna is not None:
            df2 = FillNA(df2, method=self.fillna, window=10)

        if self.impact == "datepart_regression":
            self.holidays = self.dates_to_holidays(df2.index, style='flag')
            self.regression_model = DatepartRegression(**self.regression_params)
            return self.regression_model.fit_transform(
                df2, regressor=self.holidays.astype(float)
            )
        if self.impact == "regression":
            self.holidays = self.dates_to_holidays(df2.index, style='flag').clip(
                upper=1
            )
            self.holidays['intercept'] = 1
            weights = (np.arange(df2.shape[0]) ** 0.6)[..., None]
            self.model_coef = np.linalg.lstsq(
                self.holidays.to_numpy() * weights, df2.to_numpy() * weights, rcond=None
            )[0]
            return df2 - np.dot(self.holidays.iloc[:, 0:-1], self.model_coef[0:-1])
        elif self.impact == "median_value":
            holidays = self.dates_to_holidays(
                df2.index, style='impact', holiday_impacts="value"
            )
            self.medians = df2.median()
            holidays = holidays.where(holidays == 0, holidays - self.medians)
            return df2 - holidays
        elif self.impact == "anomaly_score":
            holidays = self.dates_to_holidays(
                df2.index, style='impact', holiday_impacts="anomaly_score"
            )
            self.medians = self.anomaly_model.scores.median().fillna(1)
            return df2 * (holidays / self.medians).replace(0.0, 1.0)
        elif self.impact is None or self.impact == "create_feature":
            return df2
        else:
            raise ValueError("`impact` arg not recognized in HolidayTransformer")

    def fit_transform(self, df):
        self.fit(df)
        return self.transform(df)

    def inverse_transform(self, df):
        if self.impact == "datepart_regression":
            holidays = self.dates_to_holidays(df.index, style='flag')
            return self.regression_model.inverse_transform(
                df, regressor=holidays.astype(float)
            )
        elif self.impact == "regression":
            holidays = self.dates_to_holidays(df.index, style='flag').clip(upper=1)
            holidays['intercept'] = 1
            return df + np.dot(holidays.iloc[:, 0:-1], self.model_coef[0:-1])
        elif self.impact == "median_value":
            holidays = self.dates_to_holidays(
                df.index, style='impact', holiday_impacts="value"
            )
            holidays = holidays.where(holidays == 0, holidays - self.medians)
            return df + holidays
        elif self.impact == "anomaly_score":
            holidays = self.dates_to_holidays(
                df.index, style='impact', holiday_impacts="anomaly_score"
            )
            return df / (holidays / self.medians).replace(0.0, 1.0)
        return df

    @staticmethod
    def get_new_params(method="random"):
        holiday_params = holiday_new_params(method=method)
        holiday_params['anomaly_detector_params'] = AnomalyRemoval.get_new_params(
            method="fast"
        )
        holiday_params['remove_excess_anomalies'] = random.choices(
            [True, False], [0.9, 0.1]
        )[0]
        if method in ['fast', 'superfast']:
            # regressions are actually faster at scale due to it making the same flag for all
            holiday_params['impact'] = random.choices(
                [
                    None,
                    'datepart_regression',
                    'regression',
                ],
                [0.05, 0.4, 0.4],
            )[0]
        else:
            holiday_params['impact'] = random.choices(
                [
                    None,
                    'median_value',
                    'anomaly_score',
                    'datepart_regression',
                    'regression',
                ],
                [0.1, 0.3, 0.3, 0.1, 0.1],
            )[0]
        if holiday_params['impact'] == 'datepart_regression':
            holiday_params['regression_params'] = DatepartRegression.get_new_params(
                method=method,
                holiday_countries_used=False,
            )
        else:
            holiday_params['regression_params'] = {}
        return holiday_params


class LocalLinearTrend(EmptyTransformer):
    """Remove a rolling linear trend.
    Note this will probably perform poorly with long forecast horizons as forecast trend is simply the tail (n_future) of data's trend.

    Args:
        rolling_window (int): width of window to take trend on
        n_future (int): amount of data for the trend to be used extending beyond the edges of history.
        macro_micro (bool): when True, splits the data into separate parts (trend and residual) and later combines together in inverse
    """

    def __init__(
        self,
        rolling_window: float = 0.1,
        # n_tails: float = 0.1,
        n_future: float = 0.2,
        method: str = "mean",
        macro_micro: bool = False,
        suffix: str = "_lltmicro",
        **kwargs,
    ):
        super().__init__(name="LocalLinearTrend")
        self.rolling_window = rolling_window
        # self.n_tails = n_tails
        self.n_future = n_future
        self.method = method
        self.macro_micro = macro_micro
        self.suffix = suffix

    def _fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.dates = df.index.to_julian_date()
        if self.rolling_window <= 0:
            raise ValueError(f"rolling_window {self.rolling_window} arg is not valid")
        elif self.rolling_window < 1:
            self.rolling_window = int(self.rolling_window * len(self.dates))
        # minimum 3: window_lin_reg_mean_no_nan's trailing window holds only int((window - 1) / 2) + 1 valid
        # points, so window 2 leaves one point there, giving zero variance, a NaN slope, and NaN forecasts
        self.rolling_window = int(min(max(self.rolling_window, 3), len(self.dates)))

        """
        if self.n_tails <= 0:
            raise ValueError(f"n_tails {self.n_tails} arg is not valid")
        elif self.n_tails < 1:
            self.n_tails = int(self.n_tails * len(self.dates))
        """

        if self.n_future <= 0:
            raise ValueError(f"n_future {self.n_future} arg is not valid")
        elif self.n_future < 1:
            self.n_future = int(self.n_future * len(self.dates))

        self.dates_2d = np.repeat(self.dates.to_numpy()[..., None], df.shape[1], axis=1)
        w_1 = self.rolling_window - 1
        """
        slope, intercept = window_lin_reg(
            self.dates_2d,
            df.values,
            w=self.rolling_window,
        )
        self.slope = np.concatenate(
            [
                np.repeat(slope[0:self.n_tails].mean(axis=0)[None, ...], int(w_1 / 2), axis=0),
                slope,
                np.repeat(slope[-self.n_tails:].mean(axis=0)[None, ...], w_1 - int(w_1 / 2), axis=0)
            ]
        )
        self.intercept = np.concatenate([
            np.repeat(intercept[0:self.n_tails].mean(axis=0)[None, ...], int(w_1 / 2), axis=0),
            intercept,
            np.repeat(intercept[-self.n_tails:].mean(axis=0)[None, ...], w_1 - int(w_1 / 2), axis=0)
        ])
        """
        # rolling trend
        steps_ahd = int(w_1 / 2)
        y0 = np.repeat(np.array(df[0:1]), steps_ahd, axis=0)
        # d0 = -1 * self.dates_2d[1 : y0.shape[0] + 1][::-1]
        start_pt = self.dates_2d[0, 0]
        step = self.dates_2d[1, 0] - start_pt
        d0 = np_2d_arange(
            start_pt,
            stop=start_pt - ((y0.shape[0] + 1) * step),
            step=-step,
            num_columns=self.dates_2d.shape[1],
        )[1:][::-1]
        shape2 = (w_1 - steps_ahd, y0.shape[1])
        # end_point = self.dates_2d[-1, 0]
        # d2 = np_2d_arange(start=end_point, stop=end_point+)
        y2 = np.concatenate(
            [
                y0,
                df.to_numpy(),
                np.full(shape2, np.nan),
            ]
        )
        d = np.concatenate(
            [
                d0,
                self.dates_2d,
                np.full(shape2, np.nan),
            ]
        )
        self.slope, self.intercept = window_lin_reg_mean_no_nan(
            d, y2, w=self.rolling_window
        )

        if self.method == "mean":
            futslp = np.array([np.mean(self.slope[-self.n_future :], axis=0)])
            self.full_slope = np.concatenate(
                [
                    [np.mean(self.slope[0 : self.n_future], axis=0)],
                    self.slope,
                    futslp,
                    futslp,  # twice to have an N+1 size
                ]
            )
            futinc = np.array([np.mean(self.intercept[-self.n_future :], axis=0)])
            self.full_intercept = np.concatenate(
                [
                    [np.mean(self.intercept[0 : self.n_future], axis=0)],
                    self.intercept,
                    futinc,
                    futinc,
                ]
            )
            # self.greater_slope = self.slope[-self.n_future:].mean()
            # self.greater_intercept = self.intercept[-self.n_future:].mean()
            # self.lesser_slope = self.slope[0:self.n_future].mean()
            # self.lesser_intercept = self.intercept[0:self.n_future].mean()
        elif self.method == "median":
            futslp = np.array([np.median(self.slope[-self.n_future :], axis=0)])
            self.full_slope = np.concatenate(
                [
                    [np.median(self.slope[0 : self.n_future], axis=0)],
                    self.slope,
                    futslp,
                    futslp,  # twice to have an N+1 size
                ]
            )
            futinc = np.array([np.median(self.intercept[-self.n_future :], axis=0)])
            self.full_intercept = np.concatenate(
                [
                    [np.median(self.intercept[0 : self.n_future], axis=0)],
                    self.intercept,
                    futinc,
                    futinc,
                ]
            )
        self.full_dates = np.concatenate(
            [
                [self.dates.min() - 0.01],
                self.dates,
                [self.dates.max() + 0.01],
            ]
        )
        if self.macro_micro:
            macro = pd.DataFrame(
                self.slope * self.dates_2d + self.intercept,
                index=df.index,
                columns=df.columns,
            )
            self.columns = df.columns
            micro = (df - macro).rename(columns=lambda x: str(x) + self.suffix)
            return pd.concat([macro, micro], axis=1)
        else:
            return df - (self.slope * self.dates_2d + self.intercept)

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self._fit(df)
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        dates = df.index.to_julian_date()
        dates_2d = np.repeat(dates.to_numpy()[..., None], df.shape[1], axis=1)
        idx = self.full_dates.searchsorted(dates)
        # return df - (self.full_slope[idx] * dates_2d + self.full_intercept[idx])

        if self.macro_micro:
            macro = pd.DataFrame(
                self.full_slope[idx] * dates_2d + self.full_intercept[idx],
                index=df.index,
                columns=df.columns,
            )
            micro = (df - macro).rename(columns=lambda x: str(x) + self.suffix)
            return pd.concat([macro, micro], axis=1)
        else:
            return df - (self.full_slope[idx] * dates_2d + self.full_intercept[idx])

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.macro_micro:
            macro = df[self.columns]
            # micro names are built as str(label) + suffix in transform; select by that exact name and
            # restore the original labels positionally, so non-str labels (e.g. int) round-trip
            micro = df[[str(x) + self.suffix for x in self.columns]]
            micro.columns = self.columns
            return macro + micro
        else:
            dates = df.index.to_julian_date()
            n_cols = df.shape[1]
            dates_2d = np.repeat(dates.to_numpy()[..., None], n_cols, axis=1)
            idx = self.full_dates.searchsorted(dates)
            return df + (self.full_slope[idx] * dates_2d + self.full_intercept[idx])

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self._fit(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters"""
        return {
            "rolling_window": random.choices(
                [0.1, 90, 30, 180, 360, 0.05], [0.5, 0.1, 0.1, 0.1, 0.1, 0.2]
            )[0],
            "n_tails": random.choices(
                [0.1, 90, 30, 180, 360, 0.05], [0.5, 0.1, 0.1, 0.1, 0.1, 0.2]
            )[0],
            "n_future": random.choices(
                [0.2, 90, 360, 0.1, 0.05], [0.5, 0.1, 0.1, 0.1, 0.2]
            )[0],
            "method": random.choice(["mean", "median"]),
            "macro_micro": random.choice([True, False]),
        }


class KalmanSmoothing(EmptyTransformer):
    """Apply a Kalman Filter to smooth data given a transition matrix.

    Args:
        rows (int): number of rows to average as last record
        lag (int): use last value as this lag back, 1 is no shift, 2 is lag one from end, ie second to last
        method (str): 'additive', 'multiplicative'
        strength (float): softening parameter [0, 1], 1.0 for full difference
    """

    def __init__(
        self,
        state_transition=[[1, 1], [0, 1]],
        process_noise=[[0.1, 0.0], [0.0, 0.01]],
        observation_model=[[1, 0]],
        observation_noise: float = 1.0,
        em_iter: int = None,
        on_transform: bool = True,
        on_inverse: bool = False,
        **kwargs,
    ):
        super().__init__(name="KalmanSmoothing")
        self.state_transition = state_transition
        self.process_noise = process_noise
        self.observation_model = observation_model
        self.observation_noise = observation_noise
        self.em_iter = em_iter
        self.on_transform = on_transform
        self.on_inverse = on_inverse

    @staticmethod
    def get_new_params(method: str = "random"):
        params = new_kalman_params(method=method, allow_auto=False)
        selection = random.choices([True, False], [0.8, 0.2])[0]
        params['on_transform'] = selection
        params["on_inverse"] = not selection
        return params

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.kf = KalmanFilter(
            state_transition=self.state_transition,  # matrix A
            process_noise=self.process_noise,  # Q
            observation_model=self.observation_model,  # H
            observation_noise=self.observation_noise,  # R
        )
        if self.em_iter is not None:
            self.kf = self.kf.em(df.to_numpy().T, n_iter=self.em_iter)
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.on_transform:
            result = self.kf.smooth(df.to_numpy().T, covariances=False)
            return pd.DataFrame(
                result.observations.mean.T, index=df.index, columns=df.columns
            )
        else:
            return df

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.on_inverse:
            result = self.kf.smooth(df.to_numpy().T, covariances=False)
            return pd.DataFrame(
                result.observations.mean.T, index=df.index, columns=df.columns
            )
        else:
            return df

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)


class RegressionFilter(EmptyTransformer):
    """Models seasonal and local linear trend, and clips std dvs from this fit."""

    def __init__(
        self,
        name: str = "RegressionFilter",
        sigma: float = 2.0,
        rolling_window: int = 90,
        run_order: str = "season_first",
        regression_params: dict = None,
        holiday_params: dict = None,
        holiday_country: str = "US",
        trend_method: str = "local_linear",
        **kwargs,
    ):
        super().__init__(name=name)
        self.sigma = sigma
        self.rolling_window = rolling_window
        self.run_order = run_order
        self.regression_params = regression_params
        self.holiday_params = holiday_params
        self.holiday_country = holiday_country
        self.trend_method = trend_method

    def _fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.holiday_params is not None:
            self.holiday_params["regression_params"] = self.regression_params
            self.holiday_params["impact"] = 'datepart_regression'
            self.seasonal = HolidayTransformer(**self.holiday_params)
        else:
            if self.regression_params is None:
                self.regression_params = {
                    "regression_model": {
                        "model": "DecisionTree",
                        "model_params": {"max_depth": 4, "min_samples_split": 2},
                    },
                    "datepart_method": "common_fourier",
                    "holiday_countries_used": True,
                }
            self.seasonal = DatepartRegressionTransformer(
                **self.regression_params, holiday_country=self.holiday_country
            )
        if self.trend_method == "local_linear":
            self.trend = LocalLinearTrend(
                rolling_window=self.rolling_window
            )  # memory intensive at times
        # self.trend = RollingMeanTransformer(rolling_window=self.rolling_window, fixed=False, center=True)

        if self.run_order == 'season_first':
            deseason = self.seasonal.fit_transform(df)
            if self.trend_method == "local_linear":
                result = self.trend.fit_transform(deseason)
            else:
                trend_diff = deseason.rolling(
                    self.rolling_window, center=True, min_periods=1
                ).mean()
                result = deseason - trend_diff
        else:
            if self.trend_method == "local_linear":
                detrend = self.trend.fit_transform(df)
            else:
                trend_diff = df.rolling(
                    self.rolling_window, center=True, min_periods=1
                ).mean()
                detrend = df - trend_diff
            result = self.seasonal.fit_transform(detrend)

        std_dev = result.std() * self.sigma
        clipped = result.clip(upper=std_dev, lower=-1 * std_dev, axis=1)

        if self.run_order == 'season_first':
            if self.trend_method == "local_linear":
                retrend = self.trend.inverse_transform(clipped, trans_method='original')
            else:
                retrend = clipped + trend_diff
            original = self.seasonal.inverse_transform(retrend)
        else:
            reseason = self.seasonal.inverse_transform(clipped)
            if self.trend_method == "local_linear":
                original = self.trend.inverse_transform(
                    reseason, trans_method='original'
                )
            else:
                original = reseason + trend_diff
        return original

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self._fit(df)
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.run_order == 'season_first':
            deseason = self.seasonal.transform(df)
            if self.trend_method == "local_linear":
                result = self.trend.transform(deseason)
            else:
                trend_diff = deseason.rolling(
                    self.rolling_window, center=True, min_periods=1
                ).mean()
                result = deseason - trend_diff
        else:
            if self.trend_method == "local_linear":
                detrend = self.trend.transform(df)
            else:
                # trend_first detrends the raw input, so the rolling mean must come from df
                trend_diff = df.rolling(
                    self.rolling_window, center=True, min_periods=1
                ).mean()
                detrend = df - trend_diff
            result = self.seasonal.transform(detrend)

        std_dev = result.std() * self.sigma
        clipped = result.clip(upper=std_dev, lower=-1 * std_dev, axis=1)

        if self.run_order == 'season_first':
            if self.trend_method == "local_linear":
                retrend = self.trend.inverse_transform(clipped, trans_method='original')
            else:
                retrend = clipped + trend_diff
            original = self.seasonal.inverse_transform(retrend)
        else:
            reseason = self.seasonal.inverse_transform(clipped)
            if self.trend_method == "local_linear":
                original = self.trend.inverse_transform(
                    reseason, trans_method='original'
                )
            else:
                original = reseason + trend_diff
        return original

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """No changes made.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self._fit(df)

    def __repr__(self):
        """Print."""
        return "Transformer " + str(self.name) + ", uses standard .fit/.transform"

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters"""
        regression_params = DatepartRegressionTransformer.get_new_params(method="fast")

        if method in ["fast", 'superfast', 'scalable']:
            holiday_trans_use = False
            trend_method = "rolling_mean"
        else:
            holiday_trans_use = random.choices([True, False], [0.3, 0.7])[0]
            trend_method = random.choices(["rolling_mean", "local_linear"], [0.3, 0.7])[
                0
            ]
        if holiday_trans_use:
            holiday_params = HolidayTransformer.get_new_params(method="fast")
            holiday_params["regression_params"] = regression_params
            holiday_params["impact"] = 'datepart_regression'
        else:
            holiday_params = None

        return {
            "sigma": random.choices(
                [0.5, 1, 1.5, 2, 2.5, 3], [0.1, 0.4, 0.1, 0.3, 0.05, 0.1]
            )[0],
            "rolling_window": 90,
            "run_order": random.choices(["season_first", "trend_first"], [0.7, 0.3])[0],
            "regression_params": regression_params,
            "holiday_params": holiday_params,
            "trend_method": trend_method,
        }


class LevelShiftMagic(EmptyTransformer):
    """Detects and corrects for level shifts. May seriously skew trend.

    May look small, but is probably one of my most important contributions to time series tooling (so say I, Colin)

    A moving-sum (MOSUM) changepoint detector: compare means of a back and a
    forward window, threshold, and take one peak per group.

    Args:
        window_size (int): size of rolling window for detection (legacy methods;
            "linear_gap" uses ``scales``)
        alpha (float): detection threshold. Its scale depends on window_method:
            legacy methods multiply the standard deviation of the window score
            (typically 1-4); "linear_gap" thresholds a robust z score before its
            multiscale penalty (typically 3-6, 3.5-4 a good start). Values are not
            interchangeable between the two.
        grouping_forward_limit (int): number of periods to group nearby shifts
            (legacy methods only)
        max_level_shifts (int): maximum number of level shifts to detect per series
        alignment (str): method for sizing level shift magnitudes, None for the
            method default ("average" legacy, "linear_robust" for "linear_gap").
            Legacy methods: "average", "last_value", "rolling_diff",
            "rolling_diff_3nn", "rolling_diff_5nn", "median", "linear_robust".
            "linear_gap": "linear_robust" (Huber-detrended window levels),
            "median" (difference of window medians) or "gap" (the detector's own
            detrended gap); anything else raises.
        output (str): 'multivariate' (default, each series independent) or 'univariate'
            (detect shared level shift dates across series, sized and applied per series)
        remove_at_shift (bool): if True, remove data points at detected level shifts and fill gaps
        shift_remove_window (int): number of points to remove on each side of shift point (0, 1, or 2)
        shift_fillna (str): fillna method to use for gaps created by shift removal
        window_method (str): method for comparing forward and backward rolling windows

            - "overlap" (default): both windows include current point i, then subtract means
              backward=[i-N+1 to i], forward=[i to i+N-1], compare: rolling - rolling_forward
            - "exclusive": windows exclude current point with 1-point gap, then subtract means
              backward=[i-N to i-1], forward=[i+1 to i+N], compare: rolling - rolling_forward
            - "diff_overlap": diff data first, then overlapping windows, detect when BOTH exceed threshold
              Apply diff first, then backward=[i-N+1 to i], forward=[i to i+N-1]
              Point i is a shift if BOTH rolling and rolling_forward independently exceed threshold in same direction
            - "linear_gap": detrended pooled-slope gap between [i-N, i) and [i, i+N),
              robust z-scored, multiscale, with a bump test rejecting spikes. Unlike the
              others it neither fires on steady trends nor misses steps against the trend.
        scales (list): window sizes for "linear_gap", None uses [14, 30, 60].
            Several scales catch both close opposite steps and long subtle ones.
        deseasonalize (bool or int): "linear_gap" only, remove a median seasonal profile
            before detection; True infers the season length, an int fixes it
        anomaly_window (int): longest bump treated as an anomaly rather than a shift by
            "linear_gap", and the minimum post-shift length for tail_scan
        tail_scan (bool): "linear_gap" only (default on), also look for shifts in
            the last anomaly_window to 20 points, which window detection cannot see
        correction_mode (str): "additive" or "auto" (ratio correction for non-negative
            series that the additive correction would push below zero)
    """

    legacy_window_methods = ['overlap', 'exclusive', 'diff_overlap']
    window_methods = legacy_window_methods + ['linear_gap']
    rolling_diff_alignments = ['rolling_diff', 'rolling_diff_3nn', 'rolling_diff_5nn']
    robust_alignments = ['median', 'linear_robust']
    legacy_alignments = [
        'average',
        'last_value',
        *rolling_diff_alignments,
        *robust_alignments,
    ]
    linear_gap_alignments = ['linear_robust', 'median', 'gap']
    default_linear_gap_scales = [14, 30, 60]

    def __init__(
        self,
        window_size: int = 90,
        alpha: float = 2.5,
        grouping_forward_limit: int = 3,
        max_level_shifts: int = 20,
        alignment: str = None,
        output: str = "multivariate",
        remove_at_shift: bool = False,
        shift_remove_window: int = 0,
        shift_fillna: str = "linear",
        window_method: str = "overlap",
        scales: list = None,
        deseasonalize=False,
        anomaly_window: int = 10,
        tail_scan: bool = True,
        correction_mode: str = "additive",
        **kwargs,
    ):
        super().__init__(name="LevelShiftMagic")
        self.window_size = window_size
        self.alpha = alpha
        self.grouping_forward_limit = grouping_forward_limit
        self.max_level_shifts = max_level_shifts
        self.alignment = alignment
        self.output = output
        self.remove_at_shift = remove_at_shift
        self.shift_remove_window = shift_remove_window
        self.shift_fillna = shift_fillna
        self.window_method = window_method
        self.scales = scales
        self.deseasonalize = deseasonalize
        self.anomaly_window = anomaly_window
        self.tail_scan = tail_scan
        self.correction_mode = correction_mode

        if output not in ['multivariate', 'univariate']:
            raise ValueError(
                f"output must be 'multivariate' or 'univariate', got '{output}'"
            )
        if shift_remove_window not in [0, 1, 2]:
            raise ValueError(
                f"shift_remove_window must be 0, 1, or 2, got {shift_remove_window}"
            )
        if window_method not in self.window_methods:
            raise ValueError(
                f"window_method must be one of {self.window_methods}, got '{window_method}'"
            )
        if alignment is None:
            alignment = "linear_robust" if window_method == "linear_gap" else "average"
        valid_alignments = self.valid_alignments(window_method)
        if alignment not in valid_alignments:
            raise ValueError(
                f"alignment for window_method '{window_method}' must be one of "
                f"{valid_alignments}, got '{alignment}'"
            )
        self.alignment = alignment
        if correction_mode not in ['additive', 'auto']:
            raise ValueError(
                f"correction_mode must be 'additive' or 'auto', got '{correction_mode}'"
            )

    @classmethod
    def valid_alignments(cls, window_method):
        if window_method == "linear_gap":
            return cls.linear_gap_alignments
        return cls.legacy_alignments

    @staticmethod
    def get_new_params(method: str = "random"):
        window_method = random.choices(
            ["overlap", "exclusive", "diff_overlap", "linear_gap"],
            [0.6, 0.2, 0.2, 0.15],
        )[0]
        params = {
            "window_size": random.choices(
                [3, 4, 7, 14, 30, 70, 90, 120, 364],
                [0.03, 0.05, 0.1, 0.05, 0.4, 0.05, 0.4, 0.05, 0.1],
                k=1,
            )[0],
            "alpha": random.choices(
                [1.0, 1.8, 2.0, 2.2, 2.5, 3.0, 3.5, 4.0],
                [0.05, 0.02, 0.2, 0.02, 0.3, 0.2, 0.15, 0.1],
                k=1,
            )[0],
            "grouping_forward_limit": random.choice([2, 3, 4, 5, 6]),
            "max_level_shifts": random.choices(
                [3, 5, 8, 10, 30, 40], [0.05, 0.3, 0.05, 0.2, 0.2, 0.05]
            )[0],
            "alignment": random.choices(
                [
                    "average",
                    "last_value",
                    "rolling_diff",
                    "rolling_diff_3nn",
                    "rolling_diff_5nn",
                    "median",
                    "linear_robust",
                ],
                [0.5, 0.2, 0.15, 0.25, 0.05, 0.05, 0.1],
            )[0],
            "output": random.choices(['multivariate', 'univariate'], [0.8, 0.2])[0],
            "remove_at_shift": random.choices([True, False], [0.4, 0.6])[0],
            "shift_remove_window": random.choice([0, 1, 2]),
            "shift_fillna": random.choices(
                ['linear', 'ffill', 'mean', 'cubic', 'quadratic', "seasonal_linear"],
                [0.4, 0.2, 0.1, 0.2, 0.1, 0.01],
            )[0],
            "window_method": window_method,
            "correction_mode": random.choices(["additive", "auto"], [0.8, 0.2])[0],
        }
        if window_method == "linear_gap":
            # window_size/grouping_forward_limit are unused by linear_gap
            del params["window_size"], params["grouping_forward_limit"]
            # robust-z scale: thresholds well above the legacy std multipliers
            params["alpha"] = random.choices(
                [3.0, 3.5, 4.0, 5.0, 6.0], [0.1, 0.25, 0.35, 0.2, 0.1]
            )[0]
            # single scales miss close opposite steps (benchmark recall ~0.7 vs ~0.95)
            params["scales"] = random.choices(
                [None, [7, 14, 30, 60], [30], [60]], [0.45, 0.35, 0.1, 0.1]
            )[0]
            params["alignment"] = random.choices(
                ["linear_robust", "median", "gap"], [0.6, 0.25, 0.15]
            )[0]
            params["tail_scan"] = random.choices([True, False], [0.8, 0.2])[0]
            params["anomaly_window"] = random.choices([7, 10, 14], [0.2, 0.6, 0.2])[0]
        return params

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.window_method == "linear_gap":
            self._fit_linear_gap(df)
        elif self.output == 'univariate':
            self._fit_univariate(df)
        else:
            self._fit_multivariate(df)
        return self

    def _legacy_scores(self, df):
        """Window score, bridged candidate mask and threshold mask for legacy methods.

        Returns ``(diff, candidate_mask, threshold_mask)`` as numpy arrays in the
        last-pre-shift-row convention: ``diff`` at row f is the signed
        ``pre - post`` level estimate, so ``-diff`` is the shift size.
        """
        N = int(self.window_size)
        # windows shorter than this make 1-point edge means that the interior std
        # threshold can't calibrate, flagging edges and leaking into forecasts
        min_periods = min(N, max(3, N // 3))
        source = df.diff() if self.window_method == "diff_overlap" else df
        if self.window_method == "exclusive":
            backward_source, forward_source = source.shift(1), source.shift(-1)
        else:
            backward_source, forward_source = source, source
        rolling = backward_source.rolling(N, min_periods=min_periods).mean()
        try:
            indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=N)
            rolling_forward = forward_source.rolling(
                window=indexer, min_periods=min_periods
            ).mean()
        except Exception:
            rolling_forward = (
                forward_source.loc[::-1]
                .rolling(N, min_periods=min_periods)
                .mean()[::-1]
            )
        if self.window_method == "diff_overlap":
            # mean of first differences telescopes to step/N, so both windows only
            # agree at the first post-shift row; thresholds stay on the raw means
            threshold_back = (rolling.std() * self.alpha).to_numpy()
            threshold_fwd = (rolling_forward.std() * self.alpha).to_numpy()
            back, fwd = rolling.to_numpy(), rolling_forward.to_numpy()
            with np.errstate(invalid="ignore"):
                mask = ((back > threshold_back) & (fwd > threshold_fwd)) | (
                    (back < -threshold_back) & (fwd < -threshold_fwd)
                )
            diff = -N * (back + fwd) / 2
            # move from first post-shift row to last pre-shift row
            diff = np.vstack([diff[1:], np.full((1, diff.shape[1]), np.nan)])
            mask = np.vstack([mask[1:], np.zeros((1, mask.shape[1]), dtype=bool)])
            return diff, mask, mask
        diff = (rolling - rolling_forward).to_numpy()
        with warnings.catch_warnings():
            # all-NaN columns (missing series, short history) simply never flag
            warnings.simplefilter("ignore", RuntimeWarning)
            threshold = np.nanstd(diff, axis=0, ddof=1) * self.alpha
            mask = np.abs(diff) > threshold
        return diff, self._bridge(mask), mask

    def _bridge(self, mask):
        """Extend each candidate run forward by grouping_forward_limit rows to merge nearby groups."""
        bridged = (
            pd.DataFrame(np.where(mask, 1.0, np.nan))
            .ffill(limit=self.grouping_forward_limit)
            .notna()
            .to_numpy()
        )
        return bridged

    def _legacy_tie_tolerance(self):
        # window means fall by ~peak/N per row away from a clean step, so rows
        # within that are statistically tied
        if self.window_method == "diff_overlap":
            return 1e-12
        return 1.0 / max(int(self.window_size), 1)

    def _fit_multivariate(self, df):
        """Fit multivariate mode - each series analyzed independently."""
        diff, candidate_mask, _ = self._legacy_scores(df)
        forward_step = np.abs(df.diff().shift(-1).to_numpy())
        rows_f, cols, _ = select_run_peaks(
            np.abs(diff),
            candidate_mask,
            forward_step,
            self.max_level_shifts,
            self._legacy_tie_tolerance(),
        )
        self._finish_legacy_fit(df, diff, rows_f, cols)

    def _fit_univariate(self, df):
        """Fit univariate mode - detect level shifts common across series.

        Shared dates come from the mean of per-series squared standardised scores,
        so opposite-sign shifts in different series reinforce rather than cancel.
        Each series is then sized with its own score and corrected only where it
        individually exceeds the threshold.
        """
        self.series_mean_ = df.mean(axis=0)
        self.series_std_ = df.std(axis=0).replace(0, 1)  # Avoid division by zero
        diff, _, threshold_mask = self._legacy_scores(df)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            score_std = np.nanstd(diff, axis=0, ddof=1)
            z_squared = (diff / np.where(score_std > 0, score_std, np.nan)) ** 2
        if self.window_method == "diff_overlap":
            z_squared = np.where(threshold_mask, z_squared, 0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            combined = np.sqrt(np.nanmean(z_squared, axis=1, keepdims=True))
        combined_mask = np.nan_to_num(combined) > self.alpha
        if self.window_method != "diff_overlap":
            combined_mask = self._bridge(combined_mask)
        forward_step = (
            np.abs(df.diff().shift(-1).to_numpy()) / self.series_std_.to_numpy()
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            forward_step = np.nanmean(forward_step, axis=1, keepdims=True)
        dates, _, _ = select_run_peaks(
            combined,
            combined_mask,
            forward_step,
            self.max_level_shifts,
            self._legacy_tie_tolerance(),
        )
        C = df.shape[1]
        rows_f = np.repeat(dates, C)
        cols = np.tile(np.arange(C), dates.size)
        individually_significant = threshold_mask[rows_f, cols]
        self._finish_legacy_fit(
            df, diff, rows_f[individually_significant], cols[individually_significant]
        )
        return self

    def _legacy_increments(self, values, diff, rows_f, cols):
        """Per-break increment (``pre - post``, the lvlshft convention) by alignment."""
        T = values.shape[0]

        def at(array, offset):
            r = rows_f + offset
            inside = (r >= 0) & (r < T)
            out = np.zeros(r.shape)
            out[inside] = array[r[inside], cols[inside]]
            return out

        last_value = np.nan_to_num(at(values, 0) - at(values, 1))
        centre = np.nan_to_num(at(diff, 0))
        if self.alignment == "last_value":
            return last_value
        if self.alignment == "average":
            return (last_value + centre) / 2
        if self.alignment in ("rolling_diff_3nn", "rolling_diff_5nn"):
            reach = 1 if self.alignment == "rolling_diff_3nn" else 2
            neighbours = [
                np.nan_to_num(at(diff, k)) for k in range(-reach, reach + 1) if k
            ]
            # a NaN centre zeroed the whole legacy sum
            total = np.where(np.isnan(at(diff, 0)), 0.0, centre + sum(neighbours))
            return total / (2 * reach + 1)
        return centre

    def _finish_legacy_fit(self, df, diff, rows_f, cols):
        values = df.to_numpy(dtype=float)
        if self.alignment in self.robust_alignments:
            sizes, pre_levels = size_breaks(
                values, rows_f, cols, int(self.window_size), method=self.alignment
            )
        else:
            sizes = -self._legacy_increments(values, diff, rows_f, cols)
            pre_levels = None
        self._store_shifts(df, values, rows_f, cols, sizes, pre_levels)

    def _linear_gap_scales(self):
        if self.scales is None:
            return list(self.default_linear_gap_scales)
        if np.isscalar(self.scales):
            return [int(self.scales)]
        return [int(scale) for scale in self.scales]

    def _fit_linear_gap(self, df):
        values = df.to_numpy(dtype=float)
        detect_values = values
        if self.deseasonalize:
            detect_values, self.season_length_ = level_shift_deseasonalize(
                values, self.deseasonalize
            )
        scales = self._linear_gap_scales()
        anomaly_window = int(self.anomaly_window)
        if self.output == 'univariate':
            self.series_mean_ = df.mean(axis=0)
            self.series_std_ = df.std(axis=0).replace(0, 1)
            detector = detect_multiscale_shared
        else:
            detector = detect_multiscale
        rows_f, cols, _, gaps, used = detector(
            detect_values,
            scales,
            self.alpha,
            self.max_level_shifts,
            anomaly_window=anomaly_window,
        )
        alignment = self.alignment
        if alignment == "gap":
            sizes = gaps
            pre_levels = None
        else:
            sizes, pre_levels = size_breaks(
                detect_values, rows_f, cols, used, method=alignment
            )
        if self.tail_scan and self.max_level_shifts > 0:
            last_break = np.full(values.shape[1], -1)
            np.maximum.at(last_break, cols, rows_f)
            tail_rows, tail_cols, tail_gaps = level_shift_tail_scan(
                detect_values,
                self.alpha,
                min_post=anomaly_window,
                max_post=max(20, anomaly_window),
                last_break_rows=last_break,
            )
            # max_level_shifts is per series: tail breaks only fill free slots
            shifts_per_column = np.bincount(cols, minlength=values.shape[1])
            has_slot = shifts_per_column[tail_cols] < self.max_level_shifts
            tail_rows, tail_cols, tail_gaps = (
                tail_rows[has_slot],
                tail_cols[has_slot],
                tail_gaps[has_slot],
            )
            rows_f = np.concatenate([rows_f, tail_rows])
            cols = np.concatenate([cols, tail_cols])
            sizes = np.concatenate([sizes, tail_gaps])
            if pre_levels is not None:
                _, tail_levels = size_breaks(
                    detect_values, tail_rows, tail_cols, max(scales), method="median"
                )
                pre_levels = np.concatenate([pre_levels, tail_levels])
        self._store_shifts(df, values, rows_f, cols, sizes, pre_levels)

    def _store_shifts(self, df, values, rows_f, cols, sizes, pre_levels):
        """Build lvlshft (reverse cumsum of -size) plus optional safe ratio frame."""
        rows_f = np.asarray(rows_f, dtype=int)
        cols = np.asarray(cols, dtype=int)
        sizes = np.asarray(sizes, dtype=float)
        shift = additive_shift(values.shape, rows_f, cols, sizes)
        self.lvlshft = pd.DataFrame(shift, index=df.index, columns=df.columns)
        mask = np.zeros(values.shape, dtype=bool)
        mask[rows_f, cols] = True
        self.shift_mask_ = pd.DataFrame(mask, index=df.index, columns=df.columns)
        self.lvlshft_ratio_ = None
        if self.correction_mode == "auto" and rows_f.size:
            if pre_levels is None:
                sizing_window = (
                    max(self._linear_gap_scales())
                    if self.window_method == "linear_gap"
                    else int(self.window_size)
                )
                _, pre_levels = size_breaks(
                    values, rows_f, cols, sizing_window, method="median"
                )
            ratio_frame, ratio_columns = ratio_shift(
                values, rows_f, cols, sizes, pre_levels, shift
            )
            if ratio_columns.any():
                self.lvlshft_ratio_ = pd.DataFrame(
                    ratio_frame, index=df.index, columns=df.columns
                )
                # ratio columns are corrected multiplicatively only
                self._additive_lvlshft = self.lvlshft.copy()
                self._additive_lvlshft.loc[:, ratio_columns] = 0.0
        if self.lvlshft_ratio_ is None:
            self._additive_lvlshft = self.lvlshft

    def _expanded_shift_mask(self, df):
        """Shift points plus shift_remove_window neighbours, aligned to df."""
        base = (
            self.shift_mask_.reindex(index=df.index, columns=df.columns)
            .fillna(False)
            .astype(bool)
        )
        expanded = base.copy()
        for offset in range(1, self.shift_remove_window + 1):
            expanded |= base.shift(offset, fill_value=False)
            expanded |= base.shift(-offset, fill_value=False)
        return expanded

    def _aligned_shift(self, frame, df, fill_value):
        # future dates get the latest regime's value: 0 additive, 1 ratio
        return (
            frame.reindex(index=df.index, columns=df.columns).bfill().fillna(fill_value)
        )

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.remove_at_shift and hasattr(self, 'shift_mask_'):
            expanded_mask = self._expanded_shift_mask(df)
            filled = FillNA(df.mask(expanded_mask), method=self.shift_fillna, window=10)
            # only the removed points take filled values; unrelated gaps are left alone
            df = df.where(~expanded_mask, filled)

        result = df - self._aligned_shift(self._additive_frame(), df, 0)
        if getattr(self, 'lvlshft_ratio_', None) is not None:
            result = result / self._aligned_shift(self.lvlshft_ratio_, df, 1)
        return result

    def _additive_frame(self):
        # templates pickled before correction_mode existed only carry lvlshft
        return getattr(self, '_additive_lvlshft', self.lvlshft)

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if getattr(self, 'lvlshft_ratio_', None) is not None:
            df = df * self._aligned_shift(self.lvlshft_ratio_, df, 1)
        return df + self._aligned_shift(self._additive_frame(), df, 0)

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)

    def extract_level_shift_dates(self, df=None):
        """Extract detected level shift dates and magnitudes.

        This utility method extracts the exact dates and magnitudes of detected
        level shifts from the fitted lvlshft component by finding where the
        cumulative shift changes (via diff).

        Args:
            df (pandas.DataFrame, optional): DataFrame with same index/columns as fitted data.
                If None, uses the index from lvlshft.

        Returns:
            dict: Dictionary mapping column names to lists of dicts with keys:
                - 'date': pd.Timestamp of the level shift
                - 'magnitude': float magnitude of the shift

        Example:
            >>> lsm = LevelShiftMagic()
            >>> lsm.fit(df)
            >>> shifts = lsm.extract_level_shift_dates()
            >>> shifts['series1']
            [{'date': Timestamp('2020-01-15'), 'magnitude': 2.5}, ...]
        """
        if not hasattr(self, 'lvlshft'):
            raise ValueError("Model must be fitted before extracting level shift dates")

        lvlshft = self.lvlshft
        if df is not None:
            lvlshft = lvlshft.reindex(df.index, columns=df.columns).fillna(0.0)

        # Find where the cumulative shift changes (these are the actual shift points)
        diff = lvlshft.diff().fillna(0.0)

        candidates = {}
        for col in lvlshft.columns:
            col_diff = diff[col]
            entries = []
            for date, magnitude in col_diff[col_diff != 0].items():
                entries.append(
                    {'date': pd.Timestamp(date), 'magnitude': float(magnitude)}
                )
            candidates[col] = entries

        return candidates


LevelShiftTransformer = LevelShiftMagic


class CenterSplit(EmptyTransformer):
    """Vaguely Croston inspired approach separating occurrence from magnitude.

    Args:
        center (str): 'zero' or 'median', the value to use as most the intermittent gap
        fillna (str): a fillna method, see standard fillna methods
    """

    def __init__(
        self,
        center: str = "zero",
        fillna="linear",
        suffix: str = "_lltmicro",
        **kwargs,
    ):
        super().__init__(name="CenterSplit")
        self.center = center
        self.fillna = fillna
        self.suffix = suffix

    def _fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.center in ["zero", "0", 0]:
            mask = df != 0
            use_df = df
        elif self.center == "median":
            self.median = df.median(axis=0)
            mask = df != self.median
            use_df = df - self.median
        elif isinstance(self.center, int):
            mask = df != self.center
            use_df = df
        else:
            raise ValueError(f"CenterSplit arg center `{self.center}` not recognized")

        macro = use_df.where(mask, np.nan)

        self.columns = df.columns
        micro = use_df.where(~mask, 1).rename(columns=lambda x: str(x) + self.suffix)
        return FillNA(macro, method=self.fillna, window=10).join(micro)

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self._fit(df)
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.center in ["zero", "0", 0]:
            mask = df != 0
            use_df = df
        elif self.center == "median":
            # self.median = df.median(axis=0)
            mask = df != self.median
            use_df = df - self.median
        else:
            raise ValueError(
                f"ModifiedCroston arg center `{self.center}` not recognized"
            )

        macro = use_df.where(mask, np.nan)

        # self.columns = df.columns
        micro = use_df.where(~mask, 1).rename(columns=lambda x: str(x) + self.suffix)
        # return pd.concat([macro, micro], axis=1)
        return FillNA(macro, method=self.fillna, window=10).join(micro)

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        macro = df[self.columns]
        # micro names are built as str(label) + suffix in _fit/transform; select by that exact name and
        # restore the original labels positionally, so non-str labels (e.g. int) round-trip
        micro = df[[str(x) + self.suffix for x in self.columns]]
        micro.columns = self.columns
        if self.center == "median":
            return macro * micro + self.median
        else:
            return macro * micro

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self._fit(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters"""
        return {
            "fillna": random.choices(
                [
                    "linear",  # a bit RAM heavier than the others
                    'pchip',
                    'akima',
                    'mean',
                    'ffill',
                    "one",
                    # "SeasonalityMotifImputer1K",
                ],
                [0.1, 0.02, 0.2, 0.2, 0.3, 0.1],
            )[0],
            "center": random.choices(["zero", "median"], [0.7, 0.3])[0],
        }


class FFTFilter(EmptyTransformer):
    """Fit Fourier Transform and keep only lowest frequencies below cutoff

    Args:
        cutoff (float): smoothing value
        reverse (bool): if True, keep highest frequencies only
    """

    def __init__(
        self,
        cutoff: float = 0.1,
        reverse: bool = False,
        on_transform: bool = True,
        on_inverse: bool = False,
        **kwargs,
    ):
        super().__init__(name="FFTFilter")
        self.cutoff = cutoff
        self.reverse = reverse
        self.on_transform = on_transform
        self.on_inverse = on_inverse

    def _fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self._fit(df)
        return self

    def _filter(self, df):
        data = df.to_numpy()
        spectrum = np.fft.fft(data, axis=0)
        frequencies = np.fft.fftfreq(data.shape[0])

        # Zero out components beyond the cutoff
        if self.reverse:
            spectrum[np.abs(frequencies) < self.cutoff] = 0
        else:
            spectrum[np.abs(frequencies) > self.cutoff] = 0

        # Inverse FFT to get the smoothed data
        smoothed_data = np.real(np.fft.ifft(spectrum, axis=0))
        return pd.DataFrame(smoothed_data, index=df.index, columns=df.columns)

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.on_transform:
            return self._filter(df)
        else:
            return df

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.on_inverse:
            return self._filter(df)
        else:
            return df

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self.transform(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters"""
        return {
            "cutoff": random.choices(
                [0.005, 0.01, 0.05, 0.1, 0.14, 0.2, 0.4, 0.6, 0.8, 7, 365],
                [0.1, 0.2, 0.1, 0.24, 0.1, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1],
            )[0],
            "reverse": random.choices([False, True], [0.9, 0.1])[0],
            "on_transform": random.choices([False, True], [0.1, 0.9])[0],
            "on_inverse": random.choices([False, True], [0.9, 0.1])[0],
        }


class FFTDecomposition(EmptyTransformer):
    """FFT decomposition, then removal, then extrapolation and addition.

    Args:
        n_harmnonics (float): number of frequencies to include
        detrend (str): None, 'linear', or 'quadratic'
    """

    def __init__(
        self,
        n_harmonics: float = 0.1,
        detrend: str = "linear",
        **kwargs,
    ):
        super().__init__(name="FFTDecomposition")
        self.n_harmonics = n_harmonics
        self.detrend = detrend

    def _fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.df_columns = df.columns
        self.df_index = df.index
        self.freq = infer_frequency(df)
        # TODO: consider adding changepoint detrend to fft_class
        self.fft = fft_class(n_harm=self.n_harmonics, detrend=self.detrend)
        self.fft.fit(df.to_numpy())
        self.start_forecast_len = df.shape[0]
        self._predict(forecast_length=self.start_forecast_len)
        return df - self.predicted.reindex(df.index)

    def _predict(self, forecast_length):
        self.predicted = pd.DataFrame(
            self.fft.predict(forecast_length), columns=self.df_columns
        )
        self.predicted.index = self.df_index.union(
            pd.date_range(
                self.df_index[-1], periods=forecast_length + 1, freq=self.freq
            )
        )
        return self

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self._fit(df)
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df - self.predicted.reindex(df.index)

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if df.shape[0] > self.start_forecast_len:
            self._predict(forecast_length=df.shape[0])
        return df + self.predicted.reindex(df.index)

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self._fit(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters"""
        return {
            "n_harmonics": random.choices(
                [None, 10, 20, 0.5, -0.5, -0.95, "mid10", "mid20"],
                [0.1, 0.3, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05],
            )[0],
            "detrend": random.choices(
                [None, "linear", "quadratic", "cubic", "quartic"],
                [0.4, 0.3, 0.3, 0.1, 0.05],
            )[0],
        }


class ReplaceConstant(EmptyTransformer):
    """Replace constant, filling the NaN, then possibly reintroducing.
    If reintroducion is used, it is unlikely inverse_transform will match original exactly.

    Args:
        constant (float): target to replace
        fillna (str): None, and standard fillna methods of AutoTS
        reintroduction_model (dict): if given, attempts to predict occurrence of constant and reintroduce
    """

    def __init__(
        self,
        constant: float = 0,
        fillna: str = "linear",
        reintroduction_model: str = None,
        n_jobs: int = 1,
        **kwargs,
    ):
        super().__init__(name="ReplaceConstant")
        self.constant = constant
        self.fillna = fillna
        self.reintroduction_model = reintroduction_model
        self.n_jobs = n_jobs
        self.dominant_threshold = kwargs.pop("dominant_threshold", 0.99)
        self._dominant_columns = None
        self._vectorized = False
        self._weight_matrix = None
        self._model_columns = []
        self._probability_threshold = 0.5
        self._column_batch_size = None
        self.model = None

    def _fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.model = None
        self._vectorized = False
        self._weight_matrix = None
        self._model_columns = []
        self._probability_threshold = 0.5
        self._column_batch_size = None
        self._dominant_columns = None
        filler = FillNA(
            df.replace(self.constant, np.nan), method=self.fillna, window=10
        )
        if self.reintroduction_model is None:
            return filler

        const_mask = df == self.constant
        const_ratio = const_mask.sum(axis=0) / len(df)  # More efficient than mean
        # store which columns are overwhelmingly constant to avoid model training
        self._dominant_columns = const_ratio >= self.dominant_threshold
        candidate_columns = const_ratio[
            (const_ratio > 0) & (const_ratio < self.dominant_threshold)
        ].index
        if len(candidate_columns) == 0:
            return filler

        X = date_part(
            df.index,
            method=self.reintroduction_model.get("datepart_method", "simple_binarized"),
        )
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, index=df.index)
        X = X.astype(np.float32, copy=False)
        X_array = X.to_numpy(copy=False)

        model_name = self.reintroduction_model.get("model", "SGD")
        model_params = self.reintroduction_model.get("model_params", {}) or {}
        vectorized_flag = self.reintroduction_model.get(
            "vectorized",
            self.reintroduction_model.get("method", "").lower() == "fast",
        )
        model_columns = list(candidate_columns)
        if len(model_columns) == 0:
            return filler

        if model_name == "SGD" and vectorized_flag:
            learning_rate = float(model_params.get("learning_rate", 0.1))
            max_iter = int(model_params.get("max_iter", 5))
            l2 = float(model_params.get("l2", 0.0))
            self._probability_threshold = float(
                model_params.get("probability_threshold", 0.5)
            )
            batch_size = int(model_params.get("column_batch_size", 256))
            if batch_size <= 0:
                batch_size = 256
            self._column_batch_size = batch_size
            self._vectorized = True
            n_samples = X_array.shape[0]
            bias = np.ones((n_samples, 1), dtype=np.float32)
            X_aug = np.concatenate([X_array, bias], axis=1)
            n_features_aug = X_aug.shape[1]
            self._model_columns = model_columns
            self._weight_matrix = np.zeros(
                (n_features_aug, len(model_columns)), dtype=np.float32
            )

            # Pre-compute X_aug.T once
            X_aug_T = X_aug.T

            for start in range(0, len(model_columns), batch_size):
                stop = min(start + batch_size, len(model_columns))
                cols = model_columns[start:stop]
                target_raw = df[cols].to_numpy(copy=False)
                target = np.not_equal(target_raw, self.constant).astype(
                    np.float32, copy=False
                )
                weights = np.zeros((n_features_aug, len(cols)), dtype=np.float32)
                for _ in range(max_iter):
                    logits = X_aug @ weights
                    np.clip(logits, -20, 20, out=logits)
                    preds = 1.0 / (1.0 + np.exp(-logits))
                    error = preds - target
                    gradient = (X_aug_T @ error) / n_samples
                    if l2 > 0:
                        gradient += l2 * weights
                    weights -= learning_rate * gradient
                self._weight_matrix[:, start:stop] = weights
        else:
            y = (df[model_columns] != self.constant).astype(int)
            if y.shape[1] == 0:
                return filler
            multioutput = y.shape[1] > 1
            self.model = retrieve_classifier(
                regression_model={
                    "model": model_name,
                    "model_params": dict(model_params),
                },
                verbose=0,
                verbose_bool=False,
                random_seed=2023,
                multioutput=multioutput,
                n_jobs=self.n_jobs,
            )
            self.model.fit(X, y)
            self._model_columns = list(y.columns)
        return filler

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self._fit(df)
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return FillNA(df.replace(self.constant, np.nan), method=self.fillna, window=10)

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.reintroduction_model is None:
            return df
        dominant = self._dominant_columns
        has_vectorized_model = self._vectorized and self._weight_matrix is not None
        has_sklearn_model = self.model is not None
        if (not has_vectorized_model and not has_sklearn_model) and (
            dominant is None or not dominant.any()
        ):
            return df

        X = date_part(
            df.index,
            method=self.reintroduction_model.get("datepart_method", "simple_binarized"),
        )
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, index=df.index)
        X = X.astype(np.float32, copy=False)
        X_array = X.to_numpy(copy=False)

        # Start with original data, will modify in place
        result = df.copy()

        # Handle dominant columns (overwhelmingly constant)
        if dominant is not None and dominant.any():
            dominant_cols = dominant[dominant].index
            # Only process columns that exist in the current dataframe
            dominant_cols = [col for col in dominant_cols if col in df.columns]
            if dominant_cols:
                result[dominant_cols] = self.constant

        # Handle model-predicted columns
        if has_vectorized_model:
            # Filter to only columns that exist in df
            model_cols = [col for col in self._model_columns if col in df.columns]
            if model_cols:
                bias = np.ones((X_array.shape[0], 1), dtype=np.float32)
                X_aug = np.concatenate([X_array, bias], axis=1)
                batch_size = self._column_batch_size or len(model_cols)
                threshold = self._probability_threshold

                # Build mapping from model column name to index in weight matrix
                col_to_idx = {col: idx for idx, col in enumerate(self._model_columns)}

                for start in range(0, len(model_cols), batch_size):
                    stop = min(start + batch_size, len(model_cols))
                    cols = model_cols[start:stop]
                    # Get the correct weight indices
                    weight_indices = [col_to_idx[col] for col in cols]
                    weights = self._weight_matrix[:, weight_indices]
                    logits = X_aug @ weights
                    np.clip(logits, -20, 20, out=logits)
                    probs = 1.0 / (1.0 + np.exp(-logits))
                    # pred == 0 means reintroduce constant, pred == 1 means keep value
                    pred_matrix = (probs > threshold).astype(bool, copy=False)
                    # Apply: where pred is False (< threshold), set to constant
                    for i, col in enumerate(cols):
                        result.loc[~pred_matrix[:, i], col] = self.constant

        elif has_sklearn_model:
            # Filter to only columns that exist in df
            model_cols = [col for col in self._model_columns if col in df.columns]
            if model_cols:
                model_pred = self.model.predict(X)
                if isinstance(model_pred, pd.DataFrame):
                    pred_values = model_pred[model_cols].to_numpy(copy=False)
                else:
                    pred_values = np.asarray(model_pred, dtype=bool)
                    if pred_values.ndim == 1:
                        pred_values = pred_values.reshape(-1, 1)
                    # If model was trained on more columns, subset
                    if len(self._model_columns) != len(model_cols):
                        col_to_idx = {
                            col: idx for idx, col in enumerate(self._model_columns)
                        }
                        indices = [col_to_idx[col] for col in model_cols]
                        pred_values = pred_values[:, indices]

                # pred == 0 means reintroduce constant, pred == 1 means keep value
                for i, col in enumerate(model_cols):
                    result.loc[~pred_values[:, i].astype(bool), col] = self.constant

        return result

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self._fit(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters"""
        reintroduction_model = random.choices([None, True], [0.3, 0.7])[0]
        if reintroduction_model:
            reintroduction_model = generate_classifier_params(method='fast')
            reintroduction_model['datepart_method'] = random_datepart(method=method)
        return {
            "constant": random.choices([0, 1], [0.9, 0.1])[0],
            "reintroduction_model": reintroduction_model,
            "fillna": random.choices(
                [
                    None,
                    "linear",
                    'pchip',
                    'akima',
                    'mean',
                    'ffill',
                    "seasonal_linear",
                    "seasonal_linear_window_3",
                    # "SeasonalityMotifImputer1K",
                ],
                [0.2, 0.3, 0.2, 0.2, 0.2, 0.2, 0.01, 0.01],
            )[0],
        }


def exponential_decay(n, span=None, halflife=None):
    assert not (
        (span is not None) and (halflife is not None)
    ), "Only one of span or halflife should be provided"

    t = np.arange(n)

    if span is not None:
        decay_values = np.exp(-t / span)
    else:
        decay_values = np.exp(-np.log(2) * t / halflife)

    return decay_values


class AlignLastDiff(EmptyTransformer):
    """Shift all data relative to the last value(s) of the series.
    This version aligns based on historic diffs rather than direct values.

    Args:
        rows (int): number of rows to average as diff history. rows=1 rather different from others
        quantile (float): quantile of historic diffs to use as allowed [0, 1]
        decay_span (int): span of exponential decay which softens adjustment to no adjustment
    """

    def __init__(
        self,
        rows: int = 1,
        quantile: float = 0.5,
        decay_span: float = None,
        displacement_rows: int = 1,
        **kwargs,
    ):
        super().__init__(name="AlignLastDiff")
        self.rows = rows
        self.quantile = quantile
        self.decay_span = decay_span
        self.displacement_rows = displacement_rows
        self.adjustment = None

    @staticmethod
    def get_new_params(method: str = "random"):
        return {
            "rows": random.choices(
                [1, 2, 4, 7, 28, 90, 364, None],
                [0.2, 0.05, 0.05, 0.1, 0.05, 0.1, 0.05, 0.1],
            )[0],
            "displacement_rows": random.choices(
                [1, 2, 4, 7, 21], [0.8, 0.05, 0.05, 0.05, 0.05]
            )[0],
            "quantile": random.choices(
                [1.0, 0.9, 0.7, 0.5, 0.2, 0], [0.8, 0.05, 0.05, 0.05, 0.05, 0.05]
            )[0],
            "decay_span": random.choices(
                [None, 2, 3, 4, 90, 365], [0.6, 0.1, 0.1, 0.05, 0.1, 0.1]
            )[0],
        }

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.rows is None:
            self.rows = df.shape[0]
        # fill NaN if present (up to a limit for slight speedup)
        if np.isnan(np.sum(np.array(df)[-self.rows :])):
            local_df = df.ffill(axis=0)
        else:
            local_df = df

        self.center = df.iloc[-1, :]

        if self.rows <= 1:
            self.diff = np.abs(((local_df - local_df.shift(1)).iloc[-1:]).to_numpy())
        else:
            # positive diff = growing
            diff = (local_df - local_df.shift(1)).iloc[1:].iloc[-self.rows :]
            mask = diff > 0
            self.growth_diff = nan_quantile(diff[mask], q=self.quantile, axis=0)
            self.decline_diff = nan_quantile(diff[~mask], q=self.quantile, axis=0)

        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df

    def inverse_transform(self, df, trans_method: str = "forecast", adjustment=None):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
            adjustment (float): size of shift, utilized for adjusting the upper and lower bounds to match point forecast
        """
        if self.adjustment is not None:
            self.adjustment = adjustment
        if trans_method == "original":
            return df

        if self.adjustment is None:
            if self.displacement_rows == 1 or self.displacement_rows is None:
                displacement = df.iloc[0] - self.center  # positive is growth
            else:
                displacement = (
                    df.iloc[0 : self.displacement_rows].mean() - self.center
                )  # positive is growth

            if self.rows <= 1:
                self.adjustment = np.where(
                    np.abs(displacement) > self.diff.flatten(),
                    displacement - (self.diff.flatten() * np.sign(displacement)),
                    0,
                )
            else:
                self.adjustment = np.where(
                    displacement > 0,
                    np.where(
                        displacement > self.growth_diff,
                        displacement - self.growth_diff,
                        0,
                    ),
                    np.where(
                        displacement < self.decline_diff,
                        displacement - self.decline_diff,
                        0,
                    ),
                )
            if self.decay_span is not None:
                self.adjustment = np.repeat(
                    self.adjustment[..., np.newaxis], df.shape[0], axis=1
                ).T
                self.adjustment = (
                    self.adjustment
                    * exponential_decay(self.adjustment.shape[0], span=self.decay_span)[
                        ..., np.newaxis
                    ]
                )

        return df - self.adjustment

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)


class DiffSmoother(EmptyTransformer):
    def __init__(
        self,
        output="multivariate",
        method=None,
        transform_dict=None,
        method_params=None,
        fillna=2.0,
        n_jobs=1,
        adjustment: int = 2,
        reverse_alignment=True,
        isolated_only=False,
    ):
        """Detect anomalies on a historic dataset in the DIFFS then cumsum back to origin space.
        No inverse_transform available.

        Args:
            output (str): 'multivariate' (each series unique outliers), or 'univariate' (all series together for one outlier flag per timestamp)
            method (str): method choosen, from sklearn, AutoTS, and basic stats. Use `.get_new_params()` to see potential models
            transform_dict (dict): option but helpful, often datepart, differencing, or other standard AutoTS transformer params
            method_params (dict): parameters specific to the method, use `.get_new_params()` to see potential models
            fillna (str): how to fill anomaly values removed
            reverse_alighment (bool): if True, remove diffs then cumsum
            isolated_only (bool): if True, only standalone anomalies are used
            n_jobs (int): multiprocessing jobs, used by some methods
        """
        super().__init__(name="DiffSmoother")
        self.output = output
        self.method = method
        self.transform_dict = transform_dict
        self.method_params = method_params
        self.n_jobs = n_jobs
        self.fillna = fillna
        self.adjustment = adjustment
        self.reverse_alignment = reverse_alignment
        self.isolated_only = isolated_only

    def fit(self, df):
        """Fit.
        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self

    def transform(self, df):
        """Return differenced data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        diffs = df.diff(-1).head(df.shape[0] - 1)
        if self.transform_dict is not None:
            model = GeneralTransformer(**self.transform_dict)
            diffs = model.fit_transform(diffs)

        # integer or float is a clip based approach, others are anomaly detection
        if isinstance(self.fillna, (float, int)) and self.reverse_alignment:
            diffs = diffs.clip(
                upper=diffs[diffs > 0].std() * self.fillna,
                lower=-(diffs[diffs < 0].std() * self.fillna),
                axis=1,
            )
        else:
            # for fillna float and not reverse (not in default get_new_params) but just in case
            if isinstance(self.fillna, (float, int)):
                self.method = "rolling_zscore"
                self.method_parmas = {
                    'distribution': 'norm',
                    'alpha': norm.sf(self.fillna, 1),
                    'rolling_periods': 30,
                    'center': False,
                }
                self.transform_dict = None
                fillna = 'ffill'
            else:
                fillna = self.fillna
            self.anomalies, self.scores = detect_anomalies(
                diffs.copy().abs(),
                output=self.output,
                method=self.method,
                transform_dict=self.transform_dict,
                method_params=self.method_params,
                n_jobs=self.n_jobs,
            )
            if self.isolated_only:
                # replace all anomalies (-1) except those which are isolated (for diffs, 1, -1, -1, 1 pattern)
                # this rather assumes the anomaly is (up anom, down anom) on the diff, but that's not actually enforced
                mask = self.anomalies == -1
                mask = mask & (self.anomalies.shift(1) == 1)
                mask = mask & (self.anomalies.shift(-1) == -1)
                mask = mask & (self.anomalies.shift(-2) == 1)
                self.anomalies[mask] = 1
            if self.reverse_alignment:
                diffs = diffs.where(self.anomalies != -1, np.nan)
            else:
                # also removes any -1 in your first row of data, for giggles
                full_anom = pd.concat([df.iloc[0:1], self.anomalies])
                full_anom.index = df.index
                full_anom.columns = df.columns
                diffs = df.where(full_anom != -1, np.nan)
            if self.fillna is not None:
                diffs = FillNA(diffs, method=fillna, window=10)

        if self.reverse_alignment:
            return pd.concat([diffs, df.tail(1)]).iloc[::-1].cumsum().iloc[::-1]
        else:
            return diffs

    def fit_transform(self, df):
        """Fits and Returns Magical DataFrame
        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self.transform(df)

    @staticmethod
    def get_new_params(method="fast"):
        fillna = random.choices(
            [
                None,
                "ffill",
                "mean",
                "rolling_mean_24",
                "linear",
                'time',
                1.0,
                1.5,
                2.0,
                2.5,
                3.0,
            ],
            [0.0, 0.3, 0.1, 0.3, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        )[0]
        if isinstance(fillna, (float, int)):
            method_choice = None
            method_params = None
            transform_dict = None
            reverse_alignment = True
            isolated_only = False
        else:
            method_choice, method_params, transform_dict = anomaly_new_params(
                method=method
            )
            reverse_alignment = random.choices([True, False], [0.3, 0.7])[0]
            isolated_only = random.choice([True, False])

        return {
            "method": method_choice,
            "method_params": method_params,
            "transform_dict": None,
            "reverse_alignment": reverse_alignment,
            "isolated_only": isolated_only,
            "fillna": fillna,
        }


class HistoricValues(EmptyTransformer):
    """Overwrite (align) all forecast values with the nearest actual value in window (tail) of history.
    (affected by upstream transformers, as usual)

    Args:
        window (int): or None, the most recent n history to use for alignment
    """

    def __init__(
        self,
        window: int = None,
        **kwargs,
    ):
        super().__init__(name="HistoricValues")
        self.window = window

    def _fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        # Handle edge cases
        if df.empty:
            self.df = df.copy()
            return df

        # Validate input
        try:
            # Ensure we have numeric data (convert if possible)
            df_numeric = df.select_dtypes(include=[np.number])
            if df_numeric.empty:
                # Try to convert non-numeric columns
                df_converted = df.apply(pd.to_numeric, errors='coerce')
                if df_converted.isna().all().all():
                    # If no numeric data can be extracted, store empty DataFrame
                    self.df = pd.DataFrame(index=df.index[:0], columns=df.columns)
                    return df
                df_numeric = df_converted
        except Exception:
            # If conversion fails, store empty DataFrame as fallback
            self.df = pd.DataFrame(index=df.index[:0], columns=df.columns)
            return df

        # I am not sure a copy is necessary, but certainly is safer
        if self.window is None:
            self.df = df_numeric.copy()
        else:
            self.df = df_numeric.tail(self.window).copy()

        return df

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")

        try:
            self._fit(df)
        except Exception as e:
            # Provide more informative error message
            raise Exception(f"HistoricValues failed to fit: {str(e)}") from e

        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        # Handle edge cases gracefully
        if df.empty:
            return df.copy()

        if not hasattr(self, 'df') or self.df is None or self.df.empty:
            # If no fit data available, return unchanged
            return df.copy()

        # Check for dimension compatibility
        forecast_cols = df.shape[1]
        fitted_cols = self.df.shape[1]

        if forecast_cols != fitted_cols:
            # Handle dimension mismatch gracefully
            if forecast_cols < fitted_cols:
                # Use only the first N columns of fitted data
                m_arr = np.asarray(self.df.iloc[:, :forecast_cols])
            else:
                # Repeat/extend fitted data columns to match forecast
                # Take first column pattern and repeat as needed
                fitted_data = self.df.values
                repeats_needed = (forecast_cols + fitted_cols - 1) // fitted_cols
                extended_data = np.tile(fitted_data, (1, repeats_needed))[
                    :, :forecast_cols
                ]
                m_arr = extended_data
        else:
            m_arr = np.asarray(self.df)

        # Handle NaN values in fitted data
        if np.any(np.isnan(m_arr)):
            # For NaN values, we'll skip the historic matching and return original values
            return df.copy()

        # using loop because experience with vectorized has been high memory usage
        # also usually forecast length is relatively short
        result = []
        df_values = np.asarray(df)

        try:
            for row in df_values:
                # Handle NaN values in forecast data
                if np.any(np.isnan(row)):
                    # For rows with NaN, just return the original row
                    result.append(row[..., np.newaxis])
                else:
                    # find the closest historic value and select those values
                    result.append(
                        m_arr[np.abs(m_arr - row).argmin(axis=0), range(len(row))][
                            ..., np.newaxis
                        ]
                    )

            if not result:
                return df.copy()

            final_result = np.concatenate(result, axis=1).T
            return pd.DataFrame(final_result, index=df.index, columns=df.columns)

        except Exception as e:
            # If anything goes wrong, fall back to returning original data
            # This ensures the transformer doesn't break the pipeline
            import warnings

            warnings.warn(
                f"HistoricValues inverse_transform failed: {e}. Returning original data."
            )
            return df.copy()

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self._fit(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters"""
        return {
            "window": random.choices(
                [None, 10, 28, 100, 364, 730],
                [0.6, 0.1, 0.1, 0.1, 0.1, 0.1],
            )[0],
        }


def bkfilter_st(x, low=6, high=32, K=12, lanczos_factor=False):
    """This code is mostly from Statsmodel's bkfilter function."""
    # input is array
    omega_1 = 2.0 * np.pi / high  # convert from freq. to periodicity
    omega_2 = 2.0 * np.pi / low
    bweights = np.zeros(2 * K + 1)
    bweights[K] = (omega_2 - omega_1) / np.pi  # weight at zero freq.
    j = np.arange(1, int(K) + 1)
    weights = 1 / (np.pi * j) * (np.sin(omega_2 * j) - np.sin(omega_1 * j))
    if lanczos_factor:
        lanczos_factors = np.sinc(2 * j / (2.0 * K + 1))
        weights *= lanczos_factors
    bweights[K + j] = weights  # j is an idx
    bweights[:K] = weights[::-1]  # make symmetric weights
    bweights -= bweights.mean()  # make sure weights sum to zero
    if x.ndim == 2:
        bweights = bweights[:, None]
    return fftconvolve(x, bweights, mode='valid')


class BKBandpassFilter(EmptyTransformer):
    """More complete implementation of Baxter King Bandpass Filter
    based off the successful but somewhat confusing statmodelsfilter transformer.

    The filter extracts cyclical components in the frequency band [low, high].
    Requires minimum data length of 2*K+1 to operate.

    Args:
        low (int): Lower bound of the frequency band (in periods). Must be > 0 and < high.
        high (int): Upper bound of the frequency band (in periods). Must be > low.
        K (int): Number of filter coefficients on each side (window size = 2*K+1).
                 Larger K provides better frequency resolution but requires more data.
        lanczos_factor (bool): Whether to apply Lanczos sigma factors for improved filter characteristics.
        return_diff (bool): If True, returns the detrended series (original - cycles).
                           If False, returns only the cyclical component.
        on_transform (bool): Whether to apply filtering during transform().
        on_inverse (bool): Whether to apply filtering during inverse_transform().
    """

    def __init__(
        self,
        low: int = 6,
        high: int = 32,
        K: int = 1,
        lanczos_factor: bool = False,
        return_diff: bool = True,
        on_transform: bool = True,
        on_inverse: bool = False,
        **kwargs,
    ):
        super().__init__(name="BKBandpassFilter")
        self.low = low
        self.high = high
        self.K = K
        self.lanczos_factor = lanczos_factor
        self.return_diff = return_diff
        self.on_transform = on_transform
        self.on_inverse = on_inverse

    def _fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """

        return df

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self._fit(df)
        return self

    def filter(self, df):
        """Apply the Baxter-King bandpass filter.

        Args:
            df (pandas.DataFrame): Input dataframe

        Returns:
            pandas.DataFrame: Filtered dataframe

        Raises:
            ValueError: If parameters are invalid or data is too short
        """
        # Validate parameters
        if self.low <= 0:
            raise ValueError(f"Parameter 'low' must be positive, got {self.low}")
        if self.high <= self.low:
            raise ValueError(
                f"Parameter 'high' ({self.high}) must be greater than 'low' ({self.low})"
            )
        if self.K < 1:
            raise ValueError(f"Parameter 'K' must be at least 1, got {self.K}")

        # Guard: need at least 2*K+1 data points for convolution
        if df.shape[0] <= 2 * self.K:
            return df

        # Apply the filter
        cycles = bkfilter_st(
            np.asarray(df),
            low=self.low,
            high=self.high,
            K=self.K,
            lanczos_factor=self.lanczos_factor,
        )
        if self.return_diff:
            N = cycles.shape[0]
            start_index = (df.shape[0] - N) // 2
            end_index = start_index + N
            cycles = pd.DataFrame(
                cycles, index=df.index[start_index:end_index], columns=df.columns
            ).reindex(df.index, fill_value=0)
            return (df - cycles).ffill().bfill()
        else:
            # so the output is actually centered but using the tail axis for forecasting effectiveness
            # reindex to maintain same shape as input
            cycles_df = pd.DataFrame(
                cycles, columns=df.columns, index=df.index[-cycles.shape[0] :]
            )
            return cycles_df.reindex(df.index, method='bfill')

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.on_transform:
            return self.filter(df)
        else:
            return df

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.on_inverse:
            return self.filter(df)
        else:
            return df

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self.transform(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters"""
        selection = random.choices([True, False], [0.8, 0.2])[0]
        return {
            "low": random.choices(
                [6, 4, 7, 12, 8, 28], [0.6, 0.1, 0.1, 0.1, 0.05, 0.05]
            )[0],
            "high": random.choices(
                [32, 40, 90, 28, 364, 728], [0.5, 0.1, 0.1, 0.1, 0.15, 0.05]
            )[0],
            "K": random.choices([1, 3, 6, 12, 25], [0.7, 0.15, 0.1, 0.03, 0.02])[0],
            "lanczos_factor": random.choices(
                [True, False],
                [0.2, 0.8],
            )[0],
            "return_diff": random.choices([True, False], [0.7, 0.3])[0],
            'on_transform': selection,
            "on_inverse": not selection,
        }


class Constraint(EmptyTransformer):
    """Apply constraints (caps on values based on history).

    See base.py constraints function for argument documentation
    """

    def __init__(
        self,
        constraint_method: int = "historic_growth",
        constraint_value: int = 1.0,
        constraint_direction: str = "upper",
        constraint_regularization: int = 1.0,
        forecast_length: int = None,
        bounds_only: bool = False,
        fillna: str = None,
        **kwargs,
    ):
        super().__init__(name="Constraint")
        self.constraint_method = constraint_method
        self.constraint_value = constraint_value
        self.constraint_direction = constraint_direction
        self.constraint_regularization = constraint_regularization
        self.forecast_length = forecast_length
        self.bounds_only = bounds_only
        self.fillna = fillna
        self.adjustment = None

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        (
            self.lower_constraint,
            self.upper_constraint,
            self.train_min,
            self.train_max,
        ) = fit_constraint(
            constraint_method=self.constraint_method,
            constraint_value=self.constraint_value,
            constraint_direction=self.constraint_direction,
            constraint_regularization=self.constraint_regularization,
            bounds=False,
            df_train=df,
            forecast_length=self.forecast_length,
        )
        return self

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return df

    def inverse_transform(self, df, trans_method: str = "forecast", adjustment=None):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if trans_method == "original":
            return df
        # reusing the adjustments style arg from alignlastvalue for determining if bounds
        if not self.bounds_only or (self.bounds_only and adjustment is not None):
            forecast, up, low = apply_fit_constraint(
                forecast=df,
                lower_forecast=0,
                upper_forecast=0,
                constraint_method=self.constraint_method,
                constraint_value=self.constraint_value,
                constraint_direction=self.constraint_direction,
                constraint_regularization=self.constraint_regularization,
                bounds=False,
                lower_constraint=self.lower_constraint,
                upper_constraint=self.upper_constraint,
                train_min=self.train_min,
                train_max=self.train_max,
                fillna=self.fillna,
            )
            return forecast
        else:
            # if point forecast, don't do anything for bounds_only
            self.adjustment = True
            return df

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return df

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters"""
        params = constraint_new_params(method=method)
        params["bounds_only"] = random.choices([True, False], [0.2, 0.8])[0]
        params['fillna'] = random.choices(
            [None, "ffill", "linear"], [0.95, 0.05, 0.05]
        )[0]
        return params


class FIRFilter(EmptyTransformer):
    """Scipy firwin"""

    def __init__(
        self,
        sampling_frequency: int = 365,
        numtaps: int = 512,
        cutoff_hz: float = 30,
        window: str = "hamming",
        on_transform: bool = True,
        on_inverse: bool = False,
        bounds_only: bool = False,
        **kwargs,
    ):
        super().__init__(name="FIRFilter")
        self.sampling_frequency = sampling_frequency
        self.numtaps = numtaps
        self.cutoff_hz = cutoff_hz
        self.window = window
        self.on_transform = on_transform
        self.on_inverse = on_inverse
        self.bounds_only = bounds_only
        self.adjustment = None

    def _fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """

        return df

    def fit(self, df):
        """Learn behavior of data to change.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self._fit(df)
        return self

    def filter(self, df):
        return pd.DataFrame(
            fft_fir_filter_to_timeseries(
                df.to_numpy(),
                sampling_frequency=self.sampling_frequency,
                numtaps=self.numtaps,
                cutoff_hz=self.cutoff_hz,
                window=self.window,
            ),
            index=df.index,
            columns=df.columns,
        )

    def transform(self, df):
        """Return changed data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.on_transform:
            return self.filter(df)
        else:
            return df

    def inverse_transform(self, df, trans_method: str = "forecast", adjustment=None):
        """Return data to original *or* forecast form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        if self.on_inverse:
            # reusing the adjustments style arg from alignlastvalue for determining if bounds
            if not self.bounds_only or (self.bounds_only and adjustment is not None):
                return self.filter(df)
            else:
                # if point forecast, don't do anything for bounds_only
                self.adjustment = True
                return df
        else:
            return df

    def fit_transform(self, df):
        """Fits and Returns *Magical* DataFrame.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        return self.transform(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters"""
        selection = random.choices([True, False], [0.8, 0.2])[0]
        params = generate_random_fir_params(method=method)
        params["sampling_frequency"] = seasonal_int(include_one=False)
        nyquist = params["sampling_frequency"] / 2
        if params.get("cutoff_hz", 0) >= nyquist:
            params["cutoff_hz"] = round(nyquist * 0.9, 6)
        params["on_transform"] = selection
        params["on_inverse"] = not selection
        if not selection:
            params["bounds_only"] = random.choices([True, False], [0.2, 0.8])[0]
        else:
            params["bounds_only"] = False
        return params


class ThetaTransformer:
    def __init__(self, theta_values=[0, 2], regularization=1e-3, verbose=0):
        """
        ThetaTransformer decomposes a time series into theta lines based on the Theta method.

        Args:
            theta_values (list): List of theta coefficients to use in transformation.
            regularization (float): Regularization term for numerical stability.
            verbose (int): Verbosity level for logging.
        """
        self.theta_values = theta_values
        self.regularization = regularization
        self.verbose = verbose
        self.beta = None
        self.columns = None
        self.index = None
        self.t0 = None
        self.t_scale = None

    def _compute_time_variables(self, index):
        """
        Compute the time variable t based on the index.

        Parameters:
            index (pd.DatetimeIndex): Index for which to compute t.

        Returns:
            np.ndarray: Time variables scaled between 0 and 1.
        """
        t = (index - self.t0).total_seconds().values.reshape(-1, 1)
        # Handle the case where total_seconds is not available
        if not hasattr(t, 'reshape'):
            t = ((index.astype('int64') - self.t0.value) / 1e9).reshape(-1, 1)
        # Scale t using the original scaling factor
        t = t / self.t_scale
        return t

    def fit(self, df):
        """
        Fit the transformer to the data.

        Parameters:
            df (pd.DataFrame): DataFrame with DatetimeIndex and columns representing time series.

        Returns:
            self
        """
        self.columns = df.columns
        self.index = df.index
        n = len(df)
        self.t0 = df.index[0]
        self.t_scale = (df.index[-1] - self.t0).total_seconds()
        if self.t_scale == 0:
            self.t_scale = 1  # Avoid division by zero for constant time index

        # Compute time variable t
        t = self._compute_time_variables(df.index)
        X = np.hstack((np.ones((n, 1)), t))  # n x 2
        self.X = X

        # Compute beta coefficients for the LRL using least squares
        y = df.values  # n x m
        self.beta = np.linalg.lstsq(X, y, rcond=None)[0]  # 2 x m

        return self

    def transform(self, df):
        """
        Transform the data into theta lines.

        Parameters:
            df (pd.DataFrame): DataFrame with same index and columns as fitted.

        Returns:
            pd.DataFrame: Transformed DataFrame containing theta lines.
        """
        y = df.values  # n x m
        n = len(df)

        # Compute time variable t for the given index
        t = self._compute_time_variables(df.index)
        X = np.hstack((np.ones((n, 1)), t))  # n x 2

        # Compute LRL_t (linear regression line) for the given index
        LRL_t = X @ self.beta  # (n x 2) @ (2 x m) = n x m

        # Compute Theta lines for each theta in theta_values
        theta_lines = []
        transformed_columns = []

        for theta in self.theta_values:
            # Corrected theta line formula
            theta_line = LRL_t + theta * (y - LRL_t)  # n x m
            theta_lines.append(theta_line)
            # Create column names for this theta
            columns_theta = [f"{col}_theta{theta}" for col in self.columns]
            transformed_columns.extend(columns_theta)

        # Stack all theta lines horizontally
        transformed_data = np.hstack(theta_lines)  # n x (m * len(theta_values))

        transformed_df = pd.DataFrame(
            transformed_data, index=df.index, columns=transformed_columns
        )
        return transformed_df

    def fit_transform(self, df):
        """
        Fit the transformer to the data and then transform it.

        Parameters:
            df (pd.DataFrame): DataFrame to fit and transform.

        Returns:
            pd.DataFrame: Transformed DataFrame containing theta lines.
        """
        self.fit(df)
        return self.transform(df)

    def inverse_transform(self, df, trans_method: str = "forecast"):
        """
        Reconstruct the original data from theta lines.

        Parameters:
            df (pd.DataFrame): DataFrame with theta lines.

        Returns:
            pd.DataFrame: Reconstructed DataFrame in the original feature space.
        """
        m = len(self.columns)
        # n_theta = len(self.theta_values)

        # Extract theta lines from the transformed data
        theta_lines = []
        for i, theta in enumerate(self.theta_values):
            start_col = i * m
            end_col = (i + 1) * m
            theta_line = df.iloc[:, start_col:end_col].values  # n x m
            theta_lines.append(theta_line)

        y_reconstructed = np.mean(theta_lines, axis=0)  # n x m
        # Use weights to reconstruct the original data
        # weights = np.ones(n_theta) / n_theta
        # y_reconstructed = np.tensordot(weights, theta_lines, axes=([0], [0]))  # n x m

        reconstructed_df = pd.DataFrame(
            y_reconstructed, index=df.index, columns=self.columns
        )
        return reconstructed_df

    @staticmethod
    def get_new_params(method: str = "random"):
        return {
            "theta_values": random.choice(
                [
                    [0, 2],
                    [0.5, 1.5],
                    [0.2, 1.8],
                    [0.4, 1.6],
                    [0.6, 1.4],
                    [0.8, 1.2],
                    [0, 1, 2],
                    [0, 0.5, 1.5, 2],
                ]
            ),
        }


class ChangepointDetrend(Detrend):
    """Remove trend using changepoint features linked to a specific datetime origin."""

    def __init__(
        self,
        model: str = "Linear",
        changepoint_spacing: int = 60,
        changepoint_distance_end: int = 120,
        datepart_method: str = None,
        **kwargs,
    ):
        super().__init__(name="ChangepointDetrend")
        self.model = model
        self.changepoint_spacing = changepoint_spacing
        self.changepoint_distance_end = changepoint_distance_end
        self.datepart_method = datepart_method

    @staticmethod
    def get_new_params(method: str = "random"):
        if method == "fast":
            choice = random.choices(
                ["Linear", "Ridge", "ElasticNet"], [0.5, 0.2, 0.2], k=1
            )[0]
            # phi = random.choices([1, 0.999, 0.998, 0.99], [0.9, 0.05, 0.01, 0.01])[0]
        else:
            choice = random.choices(
                [
                    "Linear",
                    "Poisson",
                    "Tweedie",
                    "Gamma",
                    "Ridge",
                    "ElasticNet",
                ],
                [0.4, 0.1, 0.1, 0.1, 0.1, 0.1],
                k=1,
            )[0]
            # phi = random.choices([1, 0.999, 0.998, 0.99], [0.9, 0.1, 0.05, 0.05])[0]
        datepart_method = random.choices([None, "something"], [0.5, 0.5])[0]
        if datepart_method is not None:
            datepart_method = random_datepart(method=method)
        return {
            "model": choice,
            # "phi": phi,
            "changepoint_spacing": random.choices(
                [None, 6, 28, 60, 90, 120, 180, 360, 5040],
                [0.1, 0.05, 0.1, 0.1, 0.1, 0.05, 0.2, 0.1, 0.2],
            )[0],
            "changepoint_distance_end": random.choices(
                [None, 6, 28, 60, 90, 180, 360, 520, 5040],
                [0.1, 0.05, 0.1, 0.1, 0.1, 0.2, 0.1, 0.05, 0.2],
            )[0],
            "datepart_method": datepart_method,
        }

    def _create_X(self, DTindex, datepart_method=None):
        """
        Create changepoint features for given datetime index and stored changepoint dates.

        Parameters:
        DTindex (pd.DatetimeIndex): datetime index of the data

        Returns:
        pd.DataFrame: DataFrame containing changepoint features for linear regression.
        """
        # Compute time differences between DTindex and each changepoint date
        DTindex_values = DTindex.values.astype('datetime64[ns]')
        cp_dates_values = self.changepoint_dates.values.astype('datetime64[ns]')
        # Compute time differences in days
        time_diffs = (DTindex_values[:, None] - cp_dates_values[None, :]).astype(
            'timedelta64[s]'
        ) / np.timedelta64(1, 'D')
        # Apply np.maximum(0, time_diff)
        features = np.maximum(0, time_diffs)
        # Create DataFrame
        feature_names = [
            f'changepoint_{i+1}' for i in range(len(self.changepoint_dates))
        ]
        changepoint_features = pd.DataFrame(
            features, index=DTindex, columns=feature_names
        )
        if datepart_method is not None:
            x_s = date_part(DTindex, method=datepart_method, set_index=True)
            return pd.concat([changepoint_features, x_s], axis=1)
        return changepoint_features

    def fit(self, df):
        """Fits trend for later detrending using changepoint features.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        try:
            df = df.astype(float)
        except Exception:
            raise ValueError("Data Cannot Be Converted to Numeric Float")
        Y = df.copy()
        DTindex = df.index
        n = len(DTindex)
        self.origin_datetime = DTindex[0]
        if self.changepoint_spacing is None or self.changepoint_distance_end is None:
            half_yr_space = half_yr_spacing(df)
            if self.changepoint_spacing is None:
                self.changepoint_spacing = int(half_yr_space)
            if self.changepoint_distance_end is None:
                self.changepoint_distance_end = int(half_yr_space / 2)
        # Compute changepoint positions as indices
        changepoint_range_end = n - self.changepoint_distance_end
        # Adjust for cases where changepoint_distance_end >= n
        if changepoint_range_end <= 0:
            # Set changepoint_positions to include only the start position
            self.changepoint_positions = np.array([0])
        else:
            self.changepoint_positions = np.arange(
                0, changepoint_range_end, self.changepoint_spacing
            )
            self.changepoint_positions = np.append(
                self.changepoint_positions, changepoint_range_end
            )
        # Get the datetime values at the changepoint positions
        self.changepoint_dates = DTindex[self.changepoint_positions]
        # Generate changepoint features
        x_t = self._create_X(DTindex, datepart_method=self.datepart_method)
        # Fit the regression model
        self.trained_model = self._retrieve_detrend(
            detrend=self.model, multioutput=df.shape[1] > 1
        )
        self.trained_model.fit(x_t, Y)
        self.shape = df.shape
        return self

    def transform(self, df):
        """Return detrended data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        try:
            df = df.astype(float)
        except Exception:
            raise ValueError("Data Cannot Be Converted to Numeric Float")
        DTindex = df.index
        x_t = self._create_X(DTindex, datepart_method=self.datepart_method)
        # Predict trend
        trend = pd.DataFrame(
            self.trained_model.predict(x_t), index=DTindex, columns=df.columns
        )
        # Detrend data
        df_detrended = df - trend
        return df_detrended

    def inverse_transform(self, df):
        """Return data to original form.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        DTindex = df.index
        x_t = self._create_X(DTindex, datepart_method=self.datepart_method)
        # Predict trend
        trend = pd.DataFrame(
            self.trained_model.predict(x_t), index=DTindex, columns=df.columns
        )
        # Add trend back to data
        df_original = df + trend
        return df_original

    def fit_transform(self, df):
        """Fit and return detrended data.

        Args:
            df (pandas.DataFrame): input dataframe
        """
        self.fit(df)
        return self.transform(df)


class MeanPercentSplitter(EmptyTransformer):
    """Splits data into rolling means and percentages. Designed to help with intermittent demand forecasting.

    The transformer separates the level (rolling mean) from the relative magnitude (percentage).
    This can help models better predict intermittent patterns by learning the baseline level
    separately from the spikes/variations around that level.

    For truly intermittent data with many zeros, the percentage becomes the actual value when
    the rolling mean is zero, which preserves information but loses the percentage interpretation.
    Consider using CenterSplit transformer for explicit zero-handling or ReplaceConstant for
    more sophisticated intermittent demand modeling.

    Args:
        window (int or str): Rolling window size. If 'forecast_length', uses forecast_length as window.
        forecast_length (int): The forecast length to use if window == 'forecast_length'.
        min_mean_threshold (float): Minimum mean value to avoid division issues. When rolling mean
            is below this threshold, percentage will be set to the original value. Default 1e-10.
    """

    def __init__(
        self, window=10, forecast_length=None, min_mean_threshold=1e-10, **kwargs
    ):
        super().__init__(name="MeanPercentSplitter")
        self.window = window
        self.forecast_length = forecast_length
        self.min_mean_threshold = min_mean_threshold

    def fit(self, df):
        """Fit the transformer to the data.

        Args:
            df (pandas.DataFrame): Input DataFrame with pd.DatetimeIndex.
        """
        self.columns = df.columns

        # Determine the rolling window size
        if self.window == "forecast_length":
            if self.forecast_length is None:
                raise ValueError(
                    "forecast_length must be provided when window == 'forecast_length'"
                )
            self.window_size = self.forecast_length
        else:
            self.window_size = int(self.window)

        # Store the index for comparison in inverse_transform
        self.fit_index_max = df.index.max()

        return self

    def transform(self, df):
        """Transform the data by splitting into rolling means and percentages.

        Args:
            df (pandas.DataFrame): Input DataFrame with pd.DatetimeIndex.
        """
        # Use pre-computed window_size from fit()
        rolling_means = df.rolling(window=self.window_size, min_periods=1).mean()

        # Use .copy() to ensure we don't modify the original dataframe's memory
        rolling_means_values = rolling_means.to_numpy().copy()
        df_values = df.to_numpy().copy()

        # Calculate percentages, handling near-zero means more explicitly
        # When mean is very small (below threshold), use a safe fallback
        # This avoids extreme percentages while preserving information
        with np.errstate(divide='ignore', invalid='ignore'):
            percentages_values = np.where(
                np.abs(rolling_means_values) >= self.min_mean_threshold,
                df_values / rolling_means_values,
                df_values,  # When mean ≈ 0, store actual value (essentially percentage of 1)
            )

        # Handle any remaining NaN or Inf values that might slip through
        percentages_values = np.nan_to_num(
            percentages_values, nan=1.0, posinf=1.0, neginf=1.0
        )

        # Create column names more efficiently
        mean_cols = [f"{col}_Xmean" for col in df.columns]
        percentage_cols = [f"{col}_Xpercentage" for col in df.columns]

        # Build result directly from numpy arrays to avoid intermediate DataFrames
        all_cols = mean_cols + percentage_cols
        result = pd.DataFrame(
            np.column_stack([rolling_means_values, percentages_values]),
            index=df.index,
            columns=all_cols,
        )

        return result

    def inverse_transform(self, df):
        """Inverse transform the data back to original space.

        Args:
            df (pandas.DataFrame): Transformed DataFrame with rolling means and percentages.
        """
        # Extract values directly as numpy arrays to avoid intermediate DataFrame operations
        # Use .copy() to ensure we don't modify the input dataframe's memory
        n_cols = len(self.columns)
        all_values = df.to_numpy().copy()
        rolling_means_values = all_values[:, :n_cols]
        percentages_values = all_values[:, n_cols:]

        # Direct multiplication on numpy arrays (creates a new array)
        original_values = rolling_means_values * percentages_values

        original_df = pd.DataFrame(
            original_values, index=df.index, columns=self.columns
        )

        # Normalize by the final value if that is the mean of full forecast
        if self.window == "forecast_length":
            # Determine if inverse_transform is on future data
            if original_df.index.min() > self.fit_index_max:
                # Additional normalization step
                # Use the final value of the rolling mean components (from fit) to normalize the final value,
                # so that the mean of the inverse transformed components for each time series is equal to that final rolling mean value.

                # Compute mean of the inverse transformed components for each time series
                mean_values = original_values.mean(axis=0)

                # Compute normalization factor using the last row of rolling means
                finale = rolling_means_values[-1, :]
                # Avoid division by zero
                normalization_factor = np.where(
                    mean_values != 0, finale / mean_values, 1.0
                )

                # Multiply original_df by normalization_factor
                original_df = original_df * normalization_factor

        return original_df

    def fit_transform(self, df):
        """Fit to data, then transform it.

        Args:
            df (pandas.DataFrame): Input DataFrame with pd.DatetimeIndex.
        """
        self.fit(df)
        return self.transform(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        """Generate new random parameters"""
        params = {
            "window": random.choice([3, 7, 10, 24, "forecast_length"]),
            "min_mean_threshold": random.choice([1e-10, 1e-6, 1e-3, 0.01, 0.1]),
        }
        return params


class UpscaleDownscaleTransformer(EmptyTransformer):
    """
    Transformer that either upscales or downscales time series data for forecasting,
    inspired by audio processing techniques.

    Upscaling will require an increase in forecast_length (handled internally by auto_model)
    Depending on the chosen mode:

      - 'upscale': transform() increases the resolution of the data by inserting
        additional rows (using interpolation) so that (for example) a scaling factor
        of 3 creates three extra rows between every two original rows (i.e. 4× as many rows).
        inverse_transform() then downsamples (using decimation) back to the original index.

      - 'downscale': transform() downsamples the (high-resolution) data by aggregating
        blocks of rows (using either decimation or a moving average). inverse_transform()
        then upsamples (via interpolation) to recover the original index.

    Args:
        mode (str): Either 'upscale' or 'downscale'. In 'upscale' mode, transform() will
            add new rows and inverse_transform() will remove them; in 'downscale' mode,
            transform() will remove rows and inverse_transform() will add them back.
        factor (int): The scaling factor. For example, factor=3 means that for each original
            interval the upscaled data will contain (factor+1) equally spaced rows.
        down_method (str): When downsampling, the method used. Options:
            - 'decimate': simply select every (factor+1)-th row.
            - 'mean': compute the mean (i.e. moving average) over each block.
        fill_method (str): When upsampling, the interpolation method (e.g., 'linear', 'cubic').
    """

    def __init__(
        self,
        mode='upscale',
        factor=3,
        down_method='decimate',
        fill_method='linear',
        forecast_length=None,
        **kwargs,
    ):
        super().__init__(name="UpscaleDownscaleTransformer")
        if mode not in ['upscale', 'downscale']:
            raise ValueError("mode must be either 'upscale' or 'downscale'")
        if factor < 1:
            raise ValueError("factor must be at least 1")
        self.mode = mode
        self.factor = factor
        self.block_size = self.factor + 1
        self.down_method = down_method
        self.fill_method = fill_method
        self.forecast_length = forecast_length

    def fit(self, df):
        """
        Fit the transformer to the data.

        Stores the original index and columns. Also computes an approximate time delta
        (using the median difference between timestamps) which is used for resampling.

        Args:
            df (pandas.DataFrame): Input DataFrame with a pd.DatetimeIndex.
        """
        self.original_index = df.index
        self.columns = df.columns

        # Compute an approximate original time delta (assumes reasonably regular spacing)
        dt_diffs = df.index.to_series().diff().dropna()
        self.orig_delta = dt_diffs.median()  # a pandas.Timedelta
        # Future dates need the calendar offset: a fixed Timedelta (365 days, 31 days)
        try:
            self.orig_freq = infer_frequency(df.index)
        except Exception:
            self.orig_freq = None

        # When upscaling: we will insert self.factor additional rows per original interval.
        # (factor + 1) points will now represent the same interval.
        self.new_delta = self.orig_delta / self.block_size
        return self

    def _safe_fill_na(self, df, method='linear'):
        """
        Safely fill NA values with fallback strategies to prevent failures.

        Args:
            df (pandas.DataFrame): DataFrame with potential NA values
            method (str): Interpolation method to try first

        Returns:
            pandas.DataFrame: DataFrame with filled values
        """
        try:
            # Try the requested method first
            result = FillNA(df, method=method)

            # Verify the result is valid
            if result.isnull().any().any():
                # If still has NaNs, try fallback
                result = FillNA(result, method='ffill')
                if result.isnull().any().any():
                    # Final fallback
                    result = FillNA(result, method='zero')

            return result
        except Exception:
            # If the requested method fails, use safer alternatives
            try:
                return FillNA(df, method='linear')
            except Exception:
                try:
                    return FillNA(df, method='ffill')
                except Exception:
                    # Last resort - fill with zeros
                    return FillNA(df, method='zero')

    def transform(self, df):
        """
        Transform the data by either upscaling (increasing the resolution) or downscaling
        (reducing the resolution). The new index is computed so that the inverse_transform
        will ultimately yield a DataFrame with the same DatetimeIndex as the original.

        Args:
            df (pandas.DataFrame): Input DataFrame with a pd.DatetimeIndex.

        Returns:
            pandas.DataFrame: Transformed DataFrame with a new index.
        """
        if not hasattr(self, 'original_index'):
            raise RuntimeError(
                "Transformer has not been fitted. Call fit() before transform()."
            )

        if self.mode == 'upscale':
            # Create a new (high-resolution) index from the original index.
            new_index = self._create_upscaled_index(self.original_index, self.new_delta)
            # Reindex the original data to the new index. This introduces NaNs where data did not exist.
            df_up = df.reindex(new_index)
            # Use the FillNA function to interpolate the missing rows with fallback
            df_up_filled = self._safe_fill_na(df_up, method=self.fill_method)
            # Save the new index so that inverse_transform() knows how to go back.
            self.transformed_index = new_index
            return df_up_filled

        elif self.mode == 'downscale':
            # In downscale mode, we expect the input df to be high-resolution.
            # Every (factor+1)-th timestamp counted back from the last one: the downscaled series must end on the last observation
            downsampled_index = self.original_index[::-1][:: self.block_size][::-1]

            if self.down_method == 'decimate':
                # Simple decimation: select rows that exactly match the downsampled index.
                # Use intersection to handle missing indices gracefully
                available_indices = df.index.intersection(downsampled_index)
                if len(available_indices) == 0:
                    raise ValueError("No matching indices found for decimation")
                df_down = df.loc[available_indices]
                # Reindex to full downsampled_index, filling gaps if needed
                if len(available_indices) < len(downsampled_index):
                    df_down = df_down.reindex(downsampled_index)
                    df_down = self._safe_fill_na(df_down, method='ffill')
            elif self.down_method == 'mean':
                # Aggregate blocks of (factor+1) rows using the mean.
                # (If the number of rows isn’t exactly divisible, the oldest rows are dropped:
                arr = df.to_numpy()
                n_rows = arr.shape[0]
                block_size = self.block_size
                n_complete_blocks = n_rows // block_size

                if n_complete_blocks == 0:
                    raise ValueError("Insufficient data for block aggregation")

                arr = arr[n_rows - n_complete_blocks * block_size :, :]
                # Reshape so that each block is along axis 1.
                arr_reshaped = arr.reshape(n_complete_blocks, block_size, -1)
                # Compute the mean over each block (axis=1) with error handling.
                with np.errstate(all='raise'):
                    try:
                        arr_down = arr_reshaped.mean(axis=1)
                    except (FloatingPointError, RuntimeWarning):
                        # Fallback to nanmean if regular mean fails
                        arr_down = np.nanmean(arr_reshaped, axis=1)
                df_down = pd.DataFrame(
                    arr_down,
                    index=downsampled_index[-n_complete_blocks:],
                    columns=df.columns,
                )
            else:
                raise ValueError("Invalid down_method. Must be 'decimate' or 'mean'.")

            self.transformed_index = df_down.index
            # anchors forecast interpolation at the last observation
            self.last_transformed_row = df_down.iloc[-1]
            return df_down

    def inverse_transform(self, df, trans_method="forecast"):
        """
        Inverse transform the data back to the original frequency.

        In-sample data (ending within the training range) is mapped back onto the
        training index. Forecasts are mapped by row position: an upscaled forecast keeps
        every block_size-th row; a downscaled forecast places each row block_size periods
        apart (decimated rows at block ends, block means at block centres) and
        interpolates (fill_method) between them, starting from the last transformed
        training row. Output is truncated to forecast_length when set.

        Args:
            df (pandas.DataFrame): Transformed DataFrame.

        Returns:
            pandas.DataFrame: DataFrame resampled to the original frequency.
        """
        if not hasattr(self, 'transformed_index'):
            raise RuntimeError("Transformer has not been fitted/transformed properly.")

        is_forecast = df.index.max() > self.original_index[-1]
        if not is_forecast:
            if self.mode == 'upscale':
                return df.reindex(self.original_index, method='nearest')
            df_up = df.reindex(self.original_index)
            return self._safe_fill_na(df_up, method=self.fill_method)

        # Forecast rows are mapped by position, not by their dates: the inner model is
        # given the original frequency, so its labels claim one original period per row
        # when each row really spans 1/block_size (upscale) or block_size (downscale) periods.
        if self.mode == 'upscale':
            # fine step k lies k/block_size periods ahead (the upscaled index ends on the
            # last observation), so every block_size-th row lands on an original period
            values = df.iloc[self.block_size - 1 :: self.block_size].to_numpy()
            dates = self._future_dates(values.shape[0])
        else:
            # coarse step j covers periods (j-1)*block_size+1 .. j*block_size after the
            # last observation; decimated rows sit at its end, block means at its centre
            # (training labels both at the block end, so the last row is offset the same)
            centre_shift = (
                (self.block_size - 1) / 2 if self.down_method == 'mean' else 0
            )
            # a half-period grid only when centres fall between periods
            grid_per_period = 1 if float(centre_shift).is_integer() else 2
            shift = int(centre_shift * grid_per_period)
            stride = self.block_size * grid_per_period
            n_coarse = df.shape[0]
            n_grid = n_coarse * stride + 1
            # grid row 0 is the last training row, row j*stride is coarse step j
            grid = np.full((n_grid, df.shape[1]), np.nan)
            grid[stride::stride] = df.to_numpy()
            last_row = getattr(self, "last_transformed_row", None)
            if last_row is not None:
                grid[0] = last_row.reindex(df.columns).to_numpy()
            df_grid = pd.DataFrame(
                grid,
                index=self._grid_dates(n_grid, shift, grid_per_period),
                columns=df.columns,
            )
            filled = self._safe_fill_na(df_grid, method=self.fill_method).to_numpy()
            # original period k sits at grid row k*grid_per_period + shift
            n_periods = (n_grid - 1 - shift) // grid_per_period
            first_row = shift + grid_per_period
            values = filled[
                first_row : first_row + grid_per_period * n_periods : grid_per_period
            ]
            dates = self._future_dates(values.shape[0])
        if self.forecast_length is not None:
            values = values[: self.forecast_length]
        return pd.DataFrame(
            values, index=dates[: values.shape[0]], columns=df.columns
        )

    def _grid_dates(self, n_grid, shift, grid_per_period):
        """Dates for the downscale interpolation grid, whose row `shift` is the last
        observation; real dates help date-aware fill methods (seasonal_linear)."""
        last = self.original_index[-1]
        calendar_freq = getattr(self, "orig_freq", None)
        if grid_per_period == 1 and calendar_freq is not None:
            before = pd.date_range(end=last, periods=shift + 1, freq=calendar_freq)
            after = pd.date_range(start=last, periods=n_grid - shift, freq=calendar_freq)
            return before.append(after[1:])
        step = self.orig_delta / grid_per_period
        return last + (np.arange(n_grid) - shift) * step

    def _future_dates(self, periods):
        """Original-frequency dates following the training data; calendar offsets when
        inferable, since a fixed Timedelta (365 days, 31 days) drifts off period starts."""
        periods = max(int(periods), 1)
        calendar_freq = getattr(self, "orig_freq", None)
        if calendar_freq is not None:
            return pd.date_range(
                start=self.original_index[-1], periods=periods + 1, freq=calendar_freq
            )[1:]
        return pd.date_range(
            start=self.original_index[-1] + self.orig_delta,
            periods=periods,
            freq=self.orig_delta,
        )

    def _create_upscaled_index(self, original_index, new_delta):
        """
        Create a new high-resolution index given the original index and a new time delta.

        The new index starts at the first timestamp and ends at the last timestamp
        of the original index. (Some minor approximation is used if the interval does
        not divide evenly.)

        Args:
            original_index (pd.DatetimeIndex): The original index.
            new_delta (pd.Timedelta): The desired time step between rows.

        Returns:
            pd.DatetimeIndex: The upscaled index.
        """
        if len(original_index) < 2:
            raise ValueError("Original index must have at least 2 timestamps")

        start = original_index[0]
        end = original_index[-1]

        # Total seconds between start and end
        total_seconds = (end - start).total_seconds()
        new_delta_seconds = new_delta.total_seconds()
        # Compute number of periods (ensure we include both endpoints)
        periods = int(np.floor(total_seconds / new_delta_seconds) + 1)
        try:
            new_index = pd.date_range(
                start=start,
                periods=periods,
                freq=pd.Timedelta(seconds=new_delta_seconds),
            )
        except (OverflowError, ValueError) as e:
            raise ValueError(f"Failed to create date range: {e}")

        # Guarantee that the original end timestamp is included
        if new_index[-1] < end:
            try:
                new_index = new_index.append(pd.DatetimeIndex([end]))
            except Exception:
                # Use union as fallback if append fails
                new_index = new_index.union(pd.DatetimeIndex([end]))

        return new_index

    def fit_transform(self, df):
        """
        Fit to data, then transform it.

        Args:
            df (pandas.DataFrame): Input DataFrame with a pd.DatetimeIndex.

        Returns:
            pandas.DataFrame: Transformed DataFrame.
        """
        self.fit(df)
        return self.transform(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        """
        Generate new random parameters for the transformer.

        Args:
            method (str): Method to generate new parameters. (Currently only "random" is supported.)

        Returns:
            dict: Dictionary of transformer parameters.
        """
        mode = random.choice(["upscale", "downscale"])
        if mode == "upscale":
            factor = random.choice([1, 2])
        else:
            factor = random.choice([1, 2, 3, 4])
        params = {
            "mode": mode,
            "factor": factor,
            "down_method": random.choice(["decimate", "mean"]),
            "fill_method": random.choice(
                ["linear", "nearest", "ffill", "pchip", "seasonal_linear"]
            ),
        }
        return params


def upscale_downscale_forecast_lengths(
    transformations, transformation_params, forecast_length
):
    """Forecast length each transformer's inverse returns, and what the model must forecast.

    Upscale layers multiply the steps beneath them by factor + 1 and downscale layers
    divide (rounding up), so in a chain each layer has its own length.

    Returns:
        (dict of transformation key -> length that layer's inverse returns,
         int forecast length the inner model must produce)
    """
    transformation_params = transformation_params or {}
    layer_lengths = {}
    current_length = int(forecast_length)
    # same order GeneralTransformer fits in; inverses run in reverse
    for key in sorted((transformations or {}).keys()):
        layer_lengths[key] = current_length
        if transformations[key] == "UpscaleDownscaleTransformer":
            params = transformation_params.get(key) or {}
            block_size = int(params.get("factor", 3)) + 1
            if params.get("mode", "upscale") == "upscale":
                current_length = current_length * block_size
            elif params.get("down_method", "decimate") == "mean":
                # block means sit at block centres, (block_size - 1) / 2 periods before
                # the block end, so the last steps need one more block to interpolate to
                current_length = -(
                    -(2 * current_length + block_size - 1) // (2 * block_size)
                )
            else:
                current_length = -(-current_length // block_size)
    return layer_lengths, current_length


class ReconciliationTransformer(EmptyTransformer):
    """
    A transformer that:
      - Builds (or uses provided) hierarchical groupings of bottom-level columns.
      - Fills NaN with 0 before computations.
      - In transform(), aggregates bottom-level series into middle + top levels,
        appending them as new columns.
      - In inverse_transform(), reconciles forecasts (MinT or ERM) using either
        historical or forecast-based covariance, with optional Ledoit-Wolf or manual shrink,
        plus a small ridge to ensure numerical stability.
      - Returns only the reconciled bottom-level columns.

    Parameters
    ----------
    group_size : int
        Number of bottom-level series to combine into one middle-level aggregator
        if no hierarchy_map is provided.
    hierarchy_map : dict or None
        If provided, describes aggregator sums for top/middle levels. E.g.,
        ``{ "TOP": ["A","B","C","D"], "MID1":["A","B"], "MID2":["C","D"] }``.
        If None, automatically creates groups of size group_size plus a single "TOP".
    reconciliation_params : dict
        Dict of parameters for reconciliation. Structure:
          - "method": str, one of ["mint", "erm", "volatility_mint", "iterative_mint",
                                   "iterative_volatility_mint", "none"]. (default "mint")
          - "cov_source": str, one of ["historical", "forecasts"]. (default "historical")
          - "weighting": str, one of ["identity", "diagonal", "full"]. (default "diagonal")
          - "shrinkage": float in [0,1], manual shrink to diagonal. (0 => none)
          - "ledoit_wolf": bool => if True, use Ledoit-Wolf (default False)
          - "ridge": float or None => if not None, adds ridge * I to W before inversion. (default 1e-9)
          - "volatility_params": dict, parameters for volatility-weighted methods:
            * "method": str, volatility computation ("variance", "std", "cv")
            * "power": float, power for volatility weights (default 1.0)
            * "mix": float in [0,1], mixing parameter for volatility weights (default 0.5)
          - "iterative_params": dict, parameters for iterative methods:
            * "max_iterations": int, maximum iterations (default 10)
            * "convergence_threshold": float, convergence threshold (default 1e-6)
            * "damping_factor": float in (0,1), damping factor for updates (default 0.7)
    """

    def __init__(
        self,
        group_size: int = 10,
        hierarchy_map=None,
        reconciliation_params=None,
        max_memory=16,  # in GB
    ):
        super().__init__(name="ReconciliationTransformer")
        self.group_size = group_size
        self.hierarchy_map = hierarchy_map
        self.max_memory = max_memory

        # Default reconciliation params
        default_recon = {
            "method": "mint",  # "mint", "erm", "volatility_mint", "iterative_mint", "iterative_volatility_mint", or "none"
            "cov_source": "historical",  # "historical" or "forecasts"
            "weighting": "diagonal",  # "identity", "diagonal", "full"
            "shrinkage": 0.02,  # manual linear shrink
            "ledoit_wolf": False,  # if True, apply Ledoit-Wolf
            "ridge": 1e-9,  # small ridge for numerical stability (None => no ridge)
            # Parameters for volatility-weighted methods
            "volatility_params": {
                "method": "variance",  # "variance", "std", "cv"
                "power": 1.0,  # power to raise volatility weights
                "mix": 0.5,  # mixing parameter for volatility weights [0, 1]
            },
            # Parameters for iterative methods
            "iterative_params": {
                "max_iterations": 10,  # maximum iterations for iterative methods
                "convergence_threshold": 1e-6,  # convergence threshold for iterative methods
                "damping_factor": 0.7,  # damping factor for iterative weight updates
            },
        }
        if reconciliation_params is None:
            reconciliation_params = {}

        self.reconciliation_params = {**default_recon, **reconciliation_params}

        self.bottom_level_cols_ = None
        self.all_level_cols_ = None
        self.agg_matrix_ = (
            None  # The S matrix for the hierarchy: shape (n_levels_, n_bottom_)
        )
        self.n_bottom_ = None
        self.n_levels_ = None
        self.col_index_map_ = None
        self.fitted_ = False

        # We'll store historical covariance of bottom-level data
        self.cov_bottom_ = None  # shape (n_bottom_, n_bottom_)

    def fit(self, df: pd.DataFrame) -> "ReconciliationTransformer":
        """
        - Fills NaNs with 0.
        - Builds aggregator matrix S based on bottom-level columns + hierarchy map.
        - Estimates bottom-level historical covariance for future use.

        About the S matrix:
          - Suppose we have M bottom-level time series (columns).
          - We define aggregator rows for each top or middle-level aggregator. Each aggregator row
            contains 1's in the columns that belong to that aggregator, 0 otherwise.
          - Then we append the M identity rows (one per bottom-level column) at the bottom of S,
            forming a final matrix of shape (L_agg + M, M).
            => The row ordering is [ aggregator_1, aggregator_2, ..., aggregator_L_agg, bottom_1, bottom_2, ..., bottom_M ].
          - If we multiply S by a vector of bottom-level forecasts, we get a vector of length L_agg+M
            which includes top+middle aggregator sums and the original bottom-level values.

        Parameters
        ----------
        df : pd.DataFrame
            Input DataFrame with each column as a bottom-level series (wide format).

        Returns
        -------
        self : ReconciliationTransformer
            Fitted transformer.
        """
        import warnings

        # 1) Fill NaNs with 0
        df = df.fillna(0.0)

        # 2) Identify bottom-level columns
        self.bottom_level_cols_ = list(df.columns)
        n_series = len(self.bottom_level_cols_)
        n_time = len(df)

        # 3) Build or use given hierarchy
        if self.hierarchy_map is None:
            # Auto-create artificial hierarchy in groups of self.group_size
            bottom_cols = self.bottom_level_cols_
            chunked = [
                bottom_cols[i : i + self.group_size]
                for i in range(0, len(bottom_cols), self.group_size)
            ]
            hierarchy_map_auto = {}
            for i, chunk in enumerate(chunked):
                mid_name = f"MID_{i}"
                hierarchy_map_auto[mid_name] = chunk
            # Also define a top aggregator name
            top_name = "TOP"
            hierarchy_map_auto[top_name] = bottom_cols
            self.generated_hierarchy_map_ = hierarchy_map_auto
        else:
            self.generated_hierarchy_map_ = self.hierarchy_map

        # 4) Create aggregator matrix S
        all_agg_names = list(
            self.generated_hierarchy_map_.keys()
        )  # top+middle aggregator names
        L_agg = len(all_agg_names)
        M_bot = len(self.bottom_level_cols_)

        # Set dimensions first
        self.n_bottom_ = M_bot
        self.n_levels_ = L_agg + M_bot

        # 5) Performance check (after n_levels_ is set)
        method = self.reconciliation_params.get("method", "mint")
        self._check_performance_limits(n_series, n_time, method)

        # 6) Build aggregator matrix S
        # aggregator part => shape (L_agg, M_bot)
        S_agg = np.zeros((L_agg, M_bot), dtype=float)
        for row_idx, agg_name in enumerate(all_agg_names):
            bottom_list = self.generated_hierarchy_map_[agg_name]
            for b_col in bottom_list:
                col_j = self.bottom_level_cols_.index(b_col)
                S_agg[row_idx, col_j] = 1.0

        # Identity for bottom => shape (M_bot, M_bot)
        I_bottom = np.eye(M_bot)
        # Final aggregator matrix => shape (L_agg + M_bot, M_bot)
        S = np.vstack([S_agg, I_bottom])

        row_names = all_agg_names + self.bottom_level_cols_
        self.col_index_map_ = {row_names[i]: i for i in range(self.n_levels_)}
        self.agg_matrix_ = S
        self.all_level_cols_ = row_names

        # 7) Estimate bottom-level covariance from historical data:
        #    The user might choose to use it in "historical" mode in inverse_transform.
        #    shape => (M_bot, M_bot).
        bottom_data = df[self.bottom_level_cols_].values  # shape (T, M_bot)
        if len(bottom_data) < 2:
            # One timestamp cannot estimate cross-series covariance.
            self.cov_bottom_ = np.eye(self.n_bottom_)
        elif self.n_bottom_ > 1 and self.reconciliation_params.get("ledoit_wolf", False):
            self.cov_bottom_ = ledoit_wolf_covariance(
                bottom_data, assume_centered=False
            )
        else:
            # atleast_2d: np.cov returns a 0-d array for a single column (1 series)
            self.cov_bottom_ = np.atleast_2d(np.cov(bottom_data, rowvar=False))

        self.fitted_ = True
        return self

    def _check_performance_limits(self, n_series: int, n_time: int, method: str):
        """Check if dataset size might cause performance issues and warn user."""
        # might be better to generalize this function and use for all transformers at risk of high memory use
        import warnings

        # Estimate memory usage (in MB)
        matrix_size_mb = (self.n_levels_**2 * 8) / (1024**2)  # 8 bytes per float64
        time_matrix_mb = (n_time * self.n_levels_ * 8) / (1024**2)

        if method in ["iterative_mint", "iterative_volatility_mint"]:
            # Iterative methods use ~3x more memory due to temporary matrices
            estimated_memory_mb = matrix_size_mb * 3 + time_matrix_mb
            max_recommended_series = 300
        else:
            estimated_memory_mb = matrix_size_mb + time_matrix_mb
            max_recommended_series = 1000

        estimated_memory_gb = estimated_memory_mb / 1024

        # Hard limit for very large datasets
        if estimated_memory_gb > self.max_memory:
            raise ValueError(
                f"Dataset too large ({estimated_memory_gb:.1f}GB estimated memory). "
                f"Reduce group_size (current: {self.group_size}) or number of series."
            )

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fills NaNs with 0, then aggregates bottom-level series into
        middle/top levels, appending them as new columns.

        Parameters
        ----------
        df : pd.DataFrame
            A DataFrame with the bottom-level columns.

        Returns
        -------
        df_transformed : pd.DataFrame
            A DataFrame with columns for top, middle, and bottom levels.
        """
        if not self.fitted_:
            raise ValueError("Transformer has not been fitted yet.")

        df = df.fillna(0.0)

        # Y_bottom => shape (T, M_bottom)
        Y_bottom = df[self.bottom_level_cols_].values
        # Y_all => shape (T, n_levels_)
        Y_all = Y_bottom @ self.agg_matrix_.T

        df_agg = pd.DataFrame(
            Y_all,
            index=df.index,
            columns=self.all_level_cols_,
        )

        # Avoid duplicating bottom columns: keep the original bottom from df
        # and only add aggregator columns
        top_mid_cols = self.all_level_cols_[: -self.n_bottom_]
        new_agg_cols = [c for c in top_mid_cols if c not in df.columns]

        df_out = pd.concat([df, df_agg[new_agg_cols]], axis=1)
        return df_out

    def inverse_transform(
        self, df: pd.DataFrame, trans_method="forecast"
    ) -> pd.DataFrame:
        """
        Reconcile the forecasts in df (which must include top, middle, and bottom levels)
        using the method in self.reconciliation_params["method"] => "mint", "erm", or "none".

        Covariance matrix W is built depending on:
          - "cov_source" => "historical" or "forecasts"
          - "weighting" => "identity", "diagonal", or "full"
          - "ledoit_wolf" => whether to apply Ledoit-Wolf
          - "shrinkage" => scalar in [0,1] (manual shrink to diagonal)
          - "ridge" => optional float to add to diagonal for stability

        Returns only the reconciled bottom-level columns.

        Parameters
        ----------
        df : pd.DataFrame
            A DataFrame with columns for all levels (the same columns transform() produces).

        Returns
        -------
        df_reconciled_bottom : pd.DataFrame
            A DataFrame with only the bottom-level columns, reconciled to ensure hierarchical consistency.
        """
        if not self.fitted_:
            raise ValueError("Transformer has not been fitted yet.")

        df = df.fillna(0.0)

        method = self.reconciliation_params.get("method", "mint").lower()
        if method == "none":
            # No reconciliation => just return bottom portion
            return df[self.bottom_level_cols_]
        elif method not in [
            "mint",
            "erm",
            "volatility_mint",
            "iterative_mint",
            "iterative_volatility_mint",
        ]:
            raise NotImplementedError(f"Method '{method}' is not implemented.")

        # Collect other parameters
        cov_source = self.reconciliation_params.get("cov_source", "historical")
        weighting = self.reconciliation_params.get("weighting", "diagonal")
        manual_shrink = self.reconciliation_params.get("shrinkage", 0.0)
        ledoit_wolf_flag = self.reconciliation_params.get("ledoit_wolf", False)
        ridge_val = self.reconciliation_params.get("ridge", 1e-9)  # can be None

        # Collect parameters for volatility-weighted methods
        vol_params = self.reconciliation_params.get("volatility_params", {})
        volatility_method = vol_params.get("method", "variance")
        volatility_power = vol_params.get("power", 1.0)
        volatility_mix = vol_params.get("mix", 0.5)

        # Collect parameters for iterative methods
        iter_params = self.reconciliation_params.get("iterative_params", {})
        max_iterations = iter_params.get("max_iterations", 10)
        convergence_threshold = iter_params.get("convergence_threshold", 1e-6)
        damping_factor = iter_params.get("damping_factor", 0.7)

        # 1) Extract forecast matrix in correct order
        missing_cols = [c for c in self.all_level_cols_ if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"The provided DataFrame is missing these hierarchy columns: {missing_cols}"
            )
        y_all_forecast = df[self.all_level_cols_].values  # (T, n_levels_)

        # 2) Build base covariance from either historical or forecast data
        S = self.agg_matrix_  # shape => (n_levels_, n_bottom_)

        # A one-step forecast has no sample covariance. np.cov instead treats
        # the different levels as observations of one variable in that case.
        if cov_source == "historical" or (
            cov_source == "forecasts" and len(y_all_forecast) < 2
        ):
            # Use S cov_bottom S'
            # self.cov_bottom_ is (M_bottom x M_bottom)
            cov_all_base = S @ self.cov_bottom_ @ S.T
        elif cov_source == "forecasts":
            # Re-estimate from forecast data => shape (T, n_levels_)
            if ledoit_wolf_flag:
                cov_all_base = ledoit_wolf_covariance(
                    y_all_forecast, assume_centered=False
                )
            else:
                cov_all_base = np.atleast_2d(np.cov(y_all_forecast, rowvar=False))
        else:
            raise ValueError(f"Unknown cov_source: {cov_source}")

        # 3) Apply weighting mode
        n_levels = self.n_levels_
        if weighting == "identity":
            W = np.eye(n_levels)
        elif weighting == "diagonal":
            diag_vals = np.diag(cov_all_base)
            W = np.diag(diag_vals)
        elif weighting == "full":
            W = cov_all_base.copy()
        else:
            raise ValueError(f"Unknown weighting: {weighting}")

        # 4) Manual shrink => W_shrunk = alpha*diag(W) + (1 - alpha)*W
        if manual_shrink > 0.0:
            diagW = np.diag(np.diag(W))
            W = manual_shrink * diagW + (1.0 - manual_shrink) * W

        # 5) Optional ridge for stability
        # For ERM with full weighting, enforce a minimum ridge to prevent
        # ill-conditioned matrices that cause extremely slow solve operations
        if method == "erm" and weighting == "full":
            min_ridge = 1e-8
            if ridge_val is None or ridge_val < min_ridge:
                ridge_val = min_ridge

        if ridge_val is not None and ridge_val > 0.0:
            W += np.eye(n_levels) * ridge_val

        # 6) Reconcile with MinT, ERM, or enhanced methods
        if method == "mint":
            y_all_reconciled = mint_reconcile(S, y_all_forecast, W)
        elif method == "erm":
            y_all_reconciled = erm_reconcile(S, y_all_forecast, W)
        elif method == "volatility_mint":
            y_all_reconciled = volatility_weighted_mint_reconcile(
                S,
                y_all_forecast,
                W,
                self.cov_bottom_,
                volatility_method,
                volatility_power,
                volatility_mix,
            )
        elif method == "iterative_mint":
            y_all_reconciled = iterative_mint_reconcile(
                S,
                y_all_forecast,
                W,
                max_iterations,
                convergence_threshold,
                damping_factor,
            )
        elif method == "iterative_volatility_mint":
            y_all_reconciled = iterative_volatility_mint_reconcile(
                S,
                y_all_forecast,
                W,
                self.cov_bottom_,
                volatility_method,
                volatility_power,
                volatility_mix,
                max_iterations,
                convergence_threshold,
                damping_factor,
            )

        # 7) Slice out the bottom portion => last M_bottom columns
        bottom_start_idx = n_levels - self.n_bottom_
        y_bottom_reconciled = y_all_reconciled[:, bottom_start_idx:]

        # Build DataFrame
        df_bottom_reconciled = pd.DataFrame(
            y_bottom_reconciled,
            index=df.index,
            columns=self.bottom_level_cols_,
        )
        return df_bottom_reconciled

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convenience method to fit and then transform."""
        self.fit(df)
        return self.transform(df)

    @staticmethod
    def get_new_params(method: str = "random"):
        """
        Returns new random parameters for demonstration, with organized parameter structure:
         - method="mint"/"erm"/"volatility_mint"/"iterative_mint"/"iterative_volatility_mint"/"none"
         - cov_source="historical"/"forecasts"
         - weighting="identity"/"diagonal"/"full"
         - shrinkage in [0.0, 0.5]
         - ledoit_wolf in [True, False]
         - ridge in [None, 1e-9, 1e-8, 1e-5, ...]
         - volatility_params: dict with method-specific parameters
         - iterative_params: dict with method-specific parameters

        This can be adapted for random or grid-search hyperparameter tuning.
        """
        group_size = random.choice([5, 10, 20, 30])

        rec_method = random.choices(
            [
                "mint",
                "erm",
                "volatility_mint",
                "iterative_mint",
                "iterative_volatility_mint",
                "none",
            ],
            [0.25, 0.1, 0.2, 0.2, 0.15, 0.1],
        )[0]
        cov_source = random.choices(["historical", "forecasts"], [0.7, 0.3])[0]
        weighting_opts = ["identity", "diagonal", "full"]
        weighting_choice = random.choice(weighting_opts)
        led_wolf = random.choices([True, False], [0.3, 0.7])[0]
        shrink_val = random.choices(
            [0.0, 0.05, 0.1, 0.15, 0.3, 0.5, 0.7], [0.1, 0.2, 0.3, 0.2, 0.1, 0.2, 0.1]
        )[0]
        ridge_candidates = [None, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5]
        ridge_val = random.choice(ridge_candidates)

        params = {
            "group_size": group_size,
            "hierarchy_map": None,  # or generate a custom map
            "reconciliation_params": {
                "method": rec_method,
                "cov_source": cov_source,
                "weighting": weighting_choice,
                "shrinkage": shrink_val,
                "ledoit_wolf": led_wolf,
                "ridge": ridge_val,
                # Volatility parameters (only used by volatility_mint and iterative_volatility_mint)
                "volatility_params": {
                    "method": random.choice(["variance", "std", "cv"]),
                    "power": random.uniform(0.5, 2.0),
                    "mix": random.uniform(0.0, 1.0),
                },
                # Iterative parameters (only used by iterative_mint and iterative_volatility_mint)
                "iterative_params": {
                    "max_iterations": random.choice([5, 10, 15, 20]),
                    "convergence_threshold": random.choice(
                        [1e-8, 1e-7, 1e-6, 1e-5, 1e-4]
                    ),
                    "damping_factor": random.uniform(0.3, 0.9),
                },
            },
        }
        return params


# lookup dict for all non-parameterized transformers
trans_dict = {
    "None": EmptyTransformer(),
    None: EmptyTransformer(),
    "RollingMean10": RollingMeanTransformer(window=10, fixed=True),
    # "DifferencedTransformer": DifferencedTransformer(),
    "PctChangeTransformer": PctChangeTransformer(),
    "SinTrend": SinTrend(),
    "SineTrend": SinTrend(),
    "PositiveShift": PositiveShift(squared=False),
    "Log": PositiveShift(log=True),
    "CumSumTransformer": CumSumTransformer(),
    "SeasonalDifference7": SeasonalDifference(lag_1=7, method="LastValue"),
    "SeasonalDifference12": SeasonalDifference(lag_1=12, method="Mean"),
    "SeasonalDifference28": SeasonalDifference(lag_1=28, method="Mean"),
    "bkfilter": StatsmodelsFilter(method="bkfilter"),
    "cffilter": StatsmodelsFilter(method="cffilter"),
    "convolution_filter": StatsmodelsFilter(method="convolution_filter"),
    "ConvolutionFilter": ConvolutionFilter(),
    "Discretize": Discretize(discretization="center", n_bins=10),
    "DatepartRegressionLtd": DatepartRegressionTransformer(
        regression_model={
            "model": "DecisionTree",
            "model_params": {"max_depth": 4, "min_samples_split": 2},
        },
        datepart_method="recurring",
    ),
    "DatepartRegressionElasticNet": DatepartRegressionTransformer(
        regression_model={"model": "ElasticNet", "model_params": {}}
    ),
    "DatepartRegressionRandForest": DatepartRegressionTransformer(
        regression_model={"model": "RandomForest", "model_params": {}}
    ),
    "MeanDifference": MeanDifference(),
}
# have n_jobs
n_jobs_trans = {
    # datepart not included for fears it will slow it down sometimes
    "SinTrend": SinTrend(),
    "SineTrend": SinTrend(),
    "AnomalyRemoval": AnomalyRemoval,
    'HolidayTransformer': HolidayTransformer,
    'ReplaceConstant': ReplaceConstant,
    # 'DiffSmoother': DiffSmoother,
}
# transformers with parameter pass through (internal only) MUST be here
have_params = {
    "RollingMeanTransformer": RollingMeanTransformer,
    "SeasonalDifference": SeasonalDifference,
    "Discretize": Discretize,
    "CenterLastValue": CenterLastValue,
    "ShiftFirstValue": ShiftFirstValue,
    "IntermittentOccurrence": IntermittentOccurrence,
    "ClipOutliers": ClipOutliers,
    "Round": Round,
    "Slice": Slice,
    "Detrend": Detrend,
    "ScipyFilter": ScipyFilter,
    "HPFilter": HPFilter,
    "STLFilter": STLFilter,
    "EWMAFilter": EWMAFilter,
    "FastICA": FastICA,
    "PCA": PCA,
    "BTCD": BTCD,
    "AlignLastValue": AlignLastValue,
    "AnomalyRemoval": AnomalyRemoval,  # not shared as long as output is 'multivariate'
    "HolidayTransformer": HolidayTransformer,
    "LocalLinearTrend": LocalLinearTrend,
    "KalmanSmoothing": KalmanSmoothing,
    "RegressionFilter": RegressionFilter,
    "DatepartRegression": DatepartRegressionTransformer,
    "DatepartRegressionTransformer": DatepartRegressionTransformer,
    "LevelShiftMagic": LevelShiftMagic,
    "LevelShiftTransformer": LevelShiftTransformer,
    "CenterSplit": CenterSplit,
    "FFTFilter": FFTFilter,
    "FFTDecomposition": FFTDecomposition,
    "ReplaceConstant": ReplaceConstant,
    "AlignLastDiff": AlignLastDiff,
    "DiffSmoother": DiffSmoother,
    "HistoricValues": HistoricValues,
    "BKBandpassFilter": BKBandpassFilter,
    "DifferencedTransformer": DifferencedTransformer,
    "ConvolutionFilter": ConvolutionFilter,
    "Constraint": Constraint,
    "FIRFilter": FIRFilter,
    "G726Filter": G726Filter,
    "G711Scaler": G711Scaler,
    "ThetaTransformer": ThetaTransformer,
    "ChangepointDetector": ChangepointDetector,
    "ChangepointDetrend": ChangepointDetrend,
    "MeanPercentSplitter": MeanPercentSplitter,
    "UpscaleDownscaleTransformer": UpscaleDownscaleTransformer,
    "ReconciliationTransformer": ReconciliationTransformer,
    "CointegrationTransformer": CointegrationTransformer,
    "Cointegration": CointegrationTransformer,  # alias for replacement of old Cointegration
}
# where results will vary if not all series are included together
shared_trans = [
    "PCA",
    "FastICA",
    "DatepartRegression",
    "MeanDifference",
    "BTCD",
    "HolidayTransformer",  # confirmed
    "RegressionFilter",
    "ReconciliationTransformer",
    "CointegrationTransformer",
    "ChangepointDetector",  # only in some cases
]
# transformers not defined in AutoTS
external_transformers = [
    "MinMaxScaler",
    "PowerTransformer",
    "QuantileTransformer",
    "MaxAbsScaler",
    "StandardScaler",
    "RobustScaler",
    # "PCA",
    # "FastICA",
]


class GeneralTransformer(object):
    """Remove fillNA and then mathematical transformations. Has .fit(), .fit_transform(), and inverse_transform() primary methods.

    Expects a chronologically sorted pandas.DataFrame with a DatetimeIndex, only numeric data, and a 'wide' (one column per series) shape.

    Warning:
        - inverse_transform will not fully return the original data under many conditions
            * the primary intention of inverse_transform is to inverse for forecast (immediately following the historical time period) data from models, not to return original data
            * NAs filled will be returned with the filled value
            * Discretization, statsmodels filters, Round, Slice, ClipOutliers cannot be inversed
            * RollingMean, PctChange, CumSum, Seasonal Difference, and DifferencedTransformer will only return original or an immediately following forecast
                * by default 'forecast' is expected, 'original' can be set in trans_method

    Args:
        fillNA (str): method to fill NA, passed through to FillNA()
            'ffill' - fill most recent non-na value forward until another non-na value is reached
            'zero' - fill with zero. Useful for sales and other data where NA does usually mean $0.
            'mean' - fill all missing values with the series' overall average value
            'median' - fill all missing values with the series' overall median value
            'rolling_mean' - fill with last n (window = 10) values
            'rolling_mean_24' - fill with avg of last 24
            'ffill_mean_biased' - simple avg of ffill and mean
            'fake_date' - shifts forward data over nan, thus values will have incorrect timestamps
            'IterativeImputer' - sklearn iterative imputer
            most of the interpolate methods from pandas.interpolate

        transformations (dict): transformations to apply {0: "MinMaxScaler", 1: "Detrend", ...}
            'None'
            'MinMaxScaler' - Sklearn MinMaxScaler
            'PowerTransformer' - Sklearn PowerTransformer
            'QuantileTransformer' - Sklearn
            'MaxAbsScaler' - Sklearn
            'StandardScaler' - Sklearn
            'RobustScaler' - Sklearn
            'PCA, 'FastICA' - performs sklearn decomposition and returns n-cols worth of n_components
            'Detrend' - fit then remove a linear regression from the data
            'RollingMeanTransformer' - 10 period rolling average, can receive a custom window by transformation_param if used as second_transformation
            'FixedRollingMean' - same as RollingMean, but with inverse_transform disabled, so smoothed forecasts are maintained.
            'RollingMean10' - 10 period rolling average (smoothing)
            'RollingMean100thN' - Rolling mean of periods of len(train)/100 (minimum 2)
            'DifferencedTransformer' - makes each value the difference of that value and the previous value
            'PctChangeTransformer' - converts to pct_change, not recommended if lots of zeroes in data
            'SinTrend' - removes a sin trend (fitted to each column) from the data
            'CumSumTransformer' - makes value sum of all previous
            'PositiveShift' - makes all values >= 1
            'Log' - log transform (uses PositiveShift first as necessary)
            'IntermittentOccurrence' - -1, 1 for non median values
            'SeasonalDifference' - remove the last lag values from all values
            'SeasonalDifferenceMean' - remove the average lag values from all
            'SeasonalDifference7','12','28' - non-parameterized version of Seasonal
            'CenterLastValue' - center data around tail of dataset
            'Round' - round values on inverse or transform
            'Slice' - use only recent records
            'ClipOutliers' - simple remove outliers
            'Discretize' - bin or round data into groups
            'DatepartRegression' - move a trend trained on datetime index
            "ScipyFilter" - filter data (lose information but smoother!) from scipy
            "HPFilter" - statsmodels hp_filter
            "STLFilter" - seasonal decompose and keep just one part of decomposition
            "EWMAFilter" - use an exponential weighted moving average to smooth data
            "MeanDifference" - joint version of differencing
            "BTCD" - Box Tiao decomposition
            'AlignLastValue': align forecast start to end of training data
            'AnomalyRemoval': more tailored anomaly removal options
            'HolidayTransformer': detects holidays and wishes good cheer to all
            'LocalLinearTrend': rolling local trend, using tails for future and past trend
            'KalmanSmoothing': smooth using a state space model
            'RegressionFilter': fit seasonal removal and local linear trend, clip std devs away from this fit
            'LevelShiftTransformer': automatically compensate for historic level shifts in data.
            'CenterSplit': Croston inspired magnitude/occurrence split for intermittent
            "FFTFilter": filter using a fast fourier transform
            "FFTDecomposition": remove FFT harmonics, later add back
            "ReplaceConstant": replace a value with NaN, optionally fillna then later reintroduce
            "AlignLastDiff": shift forecast to be within range of historical diffs
            "DiffSmoother": smooth diffs then return to original space
            "HistoricValues": match predictions to most similar historic value and overwrite
            "BKBandpassFilter": another version of the Baxter King bandpass filter
            "Constraint": apply constraints (caps) on values
            "FIRFilter": apply a FIR filter (firwin)
            "ShiftFirstValue": similar to positive shift but uses the first values as the basis of zero
            "ThetaTransformer": decomposes into theta lines, then recombines
            "ChangepointDetrend": detrend but with changepoints, and seasonality thrown in for fun
            "ChangepointDetector": detect changepoints using advanced detector and remove associated trend
            "MeanPercentSplitter": split data into rolling mean and percent of rolling mean
            "UpscaleDownscaleTransformer": upscales and downscales
            "ReconciliationTransformer": creates hierarchies then reconciles on the way back
            "CointegrationTransformer": creates stationary features from cointegrated sets of series

        transformation_params (dict): params of transformers {0: {}, 1: {'model': 'Poisson'}, ...}
            pass through dictionary of empty dictionaries to utilize defaults

        random_seed (int): random state passed through where applicable
        forecast_length (int): length of forecast, not needed as argument for most transformers/params
    """

    def __init__(
        self,
        fillna: str = None,
        transformations: dict = {},
        transformation_params: dict = {},
        grouping: str = None,
        reconciliation: str = None,
        grouping_ids=None,
        random_seed: int = 2020,
        n_jobs: int = 1,
        holiday_country: list = None,
        verbose: int = 0,
        forecast_length: int = 90,
    ):
        self.fillna = fillna
        self.transformations = transformations
        # handle users passing in no params
        if transformation_params is None or not transformation_params:
            keys = transformations.keys()
            transformation_params = {x: {} for x in keys}
        # some transformers resolve params in place; the caller's dict is the model's
        # identity (hashed into its ID) so it must not change
        self.transformation_params = copy.deepcopy(transformation_params)

        self.grouping = grouping
        self.reconciliation = reconciliation
        self.grouping_ids = grouping_ids

        self.random_seed = random_seed
        self.n_jobs = n_jobs
        self.holiday_country = holiday_country
        self.verbose = verbose
        self.forecast_length = forecast_length
        self.transformers = {}
        self.adjustments = {}
        # upper/lower forecast inverses are different, these also must be in oddities_list
        self.bounded_oddities = [
            "AlignLastValue",
            "AlignLastDiff",
            "Constraint",
            "FIRFilter",
        ]
        # trans methods are different
        self.oddities_list = [
            "DifferencedTransformer",
            "RollingMean100thN",
            "RollingMean10thN",
            "RollingMean10",
            "RollingMean",
            "RollingMeanTransformer",
            "PctChangeTransformer",
            "CumSumTransformer",
            "SeasonalDifference",
            "SeasonalDifferenceMean",
            "SeasonalDifference7",
            "SeasonalDifference12",
            "SeasonalDifference28",
            "MeanDifference",
            "AlignLastValue",
            "AlignLastDiff",
            "Constraint",
            "FIRFilter",
        ]

    def __repr__(self):
        return f"AutoTS general purpose transformer with transformers {self.transformations}."

    @staticmethod
    def get_new_params(method="fast", **kwargs):
        return RandomTransform(transformer_list=method, **kwargs)

    def fill_na(self, df, window: int = 10):
        """
        Args:
            df (pandas.DataFrame): Datetime Indexed
            window (int): passed through to rolling mean fill technique

        Returns:
            pandas.DataFrame
        """
        # so much faster not to try to fill NaN if there aren't any NaN
        if isinstance(df, pd.DataFrame):
            # zero-column frames reach here (e.g. a short frame where every series was
            # dropped upstream); np.min has no identity for them, and there is nothing to fill
            values = df.to_numpy()
            try:
                # min propagates NaN and catches -inf, max catches +inf
                self.nan_flag = bool(values.size) and not (
                    np.isfinite(np.min(values)) and np.isfinite(np.max(values))
                )
                if self.nan_flag and self.fillna is not None:
                    # fill methods only look for NaN, so inf would pass through them
                    df = df.replace([np.inf, -np.inf], np.nan)
            except (TypeError, ValueError):  # non-numeric dtypes: let FillNA decide
                self.nan_flag = True
        else:
            self.nan_flag = np.isnan(np.min(np.array(df)))
        if self.nan_flag:
            return FillNA(df, method=self.fillna, window=window)
        else:
            return df

    @classmethod
    def retrieve_transformer(
        self,
        transformation: str = None,
        param: dict = {},
        df=None,
        random_seed: int = 2020,
        n_jobs: int = 1,
        holiday_country: list = None,
        forecast_length: int = 90,
    ):
        """Retrieves a specific transformer object from a string.

        Args:
            df (pandas.DataFrame): Datetime Indexed - required to set params for some transformers
            transformation (str): name of desired method
            param (dict): dict of kwargs to pass (legacy: an actual param)

        Returns:
            transformer object
        """

        if transformation in (trans_dict.keys()):
            return trans_dict[transformation]

        elif transformation in n_jobs_trans.keys():
            return n_jobs_trans[transformation](n_jobs=n_jobs, **param)

        # these need holiday_country
        elif transformation in ["DatepartRegression", "DatepartRegressionTransformer"]:
            return DatepartRegression(
                holiday_country=holiday_country, **param
            )  # n_jobs=n_jobs,

        elif transformation in ["RegressionFilter"]:
            return RegressionFilter(
                holiday_country=holiday_country, n_jobs=n_jobs, **param
            )
        elif transformation in [
            "Constraint",
            "MeanPercentSplitter",
            "Slice",
            "UpscaleDownscaleTransformer",
        ]:
            return have_params[transformation](forecast_length=forecast_length, **param)

        elif transformation == "MinMaxScaler":
            from sklearn.preprocessing import MinMaxScaler

            return MinMaxScaler()

        elif transformation == "PowerTransformer":
            from sklearn.preprocessing import PowerTransformer

            return PowerTransformer(method="yeo-johnson", standardize=True, copy=True)

        elif transformation == "QuantileTransformer":
            from sklearn.preprocessing import QuantileTransformer

            quants = param.get("n_quantiles", 1000)
            if quants == "quarter":
                quants = int(df.shape[0] / 4)
            elif quants == "fifth":
                quants = int(df.shape[0] / 5)
            elif quants == "tenth":
                quants = int(df.shape[0] / 10)
            else:
                quants = quants if df.shape[0] > quants else int(df.shape[0] / 3)
            return QuantileTransformer(
                copy=True, **{**param, "n_quantiles": max(1, quants)}
            )

        elif transformation == "StandardScaler":
            try:
                from sklearn.preprocessing import StandardScaler as SS

                return SS(copy=True)
            except Exception:
                return StandardScaler()

        elif transformation == "MaxAbsScaler":
            from sklearn.preprocessing import MaxAbsScaler

            return MaxAbsScaler(copy=True)

        elif transformation == "RobustScaler":
            from sklearn.preprocessing import RobustScaler

            return RobustScaler(copy=True)

        elif False:  #  OLD  for transformation == "PCA"
            from sklearn.decomposition import PCA

            # could probably may it work, but this is simpler
            if df.shape[1] > df.shape[0]:
                raise ValueError("PCA fails when n series > n observations")
            return PCA(
                n_components=min(df.shape), whiten=False, random_state=random_seed
            )

        elif transformation == "FastICA":
            if df.shape[1] > 5000:
                raise ValueError("FastICA fails with > 5000 series for speed reasons")
            # the module's wrapper class (not the raw sklearn estimator): sklearn
            # silently caps n_components at n_samples, and the raw estimator then
            # returns fewer columns than _fit_one rebuilds with. Same reason the
            # PCA branch above was retired.
            return FastICA(**{"random_state": random_seed, **(param or {})})

        elif transformation in ["RollingMean", "FixedRollingMean"]:
            param = 10 if param is None else param
            if not str(param).isdigit():
                window = int("".join([s for s in str(param) if s.isdigit()]))
                window = int(df.shape[0] / window)
            else:
                window = int(param)
            window = 2 if window < 2 else window
            self.window = window
            if transformation == "FixedRollingMean":
                transformer = RollingMeanTransformer(window=self.window, fixed=True)
            else:
                transformer = RollingMeanTransformer(window=self.window, fixed=False)
            return transformer

        elif transformation in ["SeasonalDifferenceMean"]:
            return SeasonalDifference(lag_1=param, method="Mean")

        elif transformation == "RollingMean100thN":
            window = int(df.shape[0] / 100)
            window = 2 if window < 2 else window
            self.window = window
            return RollingMeanTransformer(window=self.window, fixed=True)

        elif transformation == "RollingMean10thN":
            window = int(df.shape[0] / 10)
            window = 2 if window < 2 else window
            self.window = window
            return RollingMeanTransformer(window=self.window, fixed=True)

        # must be at bottom as it has duplicates of above inside
        elif transformation in list(have_params.keys()):
            return have_params[transformation](**param)

        else:
            print(
                f"Transformation {transformation} not known or improperly entered, returning untransformed df"
            )
            return EmptyTransformer()

    def set_inverse_forecast_length(self, forecast_length):
        """Set the forecast length `inverse_transform` returns, without refitting.

        Only for transformers whose inverse output length depends on it. The others,
        and self.forecast_length, use it as a fit parameter and so are left alone.
        """
        layer_lengths, _ = upscale_downscale_forecast_lengths(
            self.transformations, self.transformation_params, forecast_length
        )
        for key, transformer in self.transformers.items():
            if isinstance(transformer, UpscaleDownscaleTransformer):
                transformer.forecast_length = layer_lengths[key]

    def _first_fit(self, df):
        # fill NaN
        df = self.fill_na(df)

        self.df_index = df.index
        self.df_colnames = df.columns
        return df

    def _fit_one(self, df, i):
        transformation = self.transformations[i]
        forecast_length = self.forecast_length
        if transformation == "UpscaleDownscaleTransformer" and forecast_length:
            # a layer inside another upscale/downscale returns a rescaled length
            forecast_length = upscale_downscale_forecast_lengths(
                self.transformations, self.transformation_params, forecast_length
            )[0][i]
        self.transformers[i] = self.retrieve_transformer(
            transformation=transformation,
            df=df,
            param=self.transformation_params[i],
            random_seed=self.random_seed,
            n_jobs=self.n_jobs,
            holiday_country=self.holiday_country,
            forecast_length=forecast_length,
        )
        df = self.transformers[i].fit_transform(df)
        # convert to DataFrame only if it isn't already
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(df, index=self.df_index, columns=self.df_colnames)
        # update index reference if sliced
        if transformation in expanding_transformers:
            self.df_index = df.index
            self.df_colnames = df.columns
        # df = df.replace([np.inf, -np.inf], 0)  # .fillna(0)
        return df

    def _fit(self, df):
        df = self._first_fit(df)

        try:
            for i in sorted(self.transformations.keys()):
                df = self._fit_one(df, i)
        except Exception as e:
            err_str = f"Transformer {self.transformations[i]} failed on fit"
            if self.verbose >= 1:
                err_str += f" from params {self.fillna} {self.transformation_params} with error {repr(e)}"
            raise Exception(err_str) from e
        # df = df.replace([np.inf, -np.inf], 0)  # .fillna(0)
        return df

    def fit(self, df):
        """Apply transformations and return transformer object.

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """
        self._fit(df)
        return self

    def fit_transform(self, df):
        """Directly fit and apply transformations to convert df."""
        return self._fit(df)

    def _transform_one(self, df, i):
        transformation = self.transformations[i]
        df = self.transformers[i].transform(df)
        # convert to DataFrame only if it isn't already
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(df, index=self.df_index, columns=self.df_colnames)
        # update index reference if sliced
        if transformation in expanding_transformers:
            self.df_index = df.index
            self.df_colnames = df.columns
        return df

    def transform(self, df):
        """Apply transformations to convert df."""
        df = df.copy()
        """
        if self.grouping is not None:
            df = self.hier.transform(df)
        """
        # fill NaN
        df = self._first_fit(df)
        # transformations
        i = 0
        for i in sorted(self.transformations.keys()):
            df = self._transform_one(df, i)
        # df = df.replace([np.inf, -np.inf], 0)  # .fillna(0)
        return df

    def _inverse_one(self, df, i, trans_method='forecast', bounds=False):
        self.c_trans_n = self.transformations[i]
        if self.c_trans_n in self.oddities_list:
            if self.c_trans_n in self.bounded_oddities:
                if not bounds:
                    adjustment = None
                else:
                    adjustment = self.adjustments.get(i, None)
                df = self.transformers[i].inverse_transform(
                    df,
                    trans_method=trans_method,
                    adjustment=adjustment,
                )
                if not bounds:
                    self.adjustments[i] = self.transformers[i].adjustment
            else:
                df = self.transformers[i].inverse_transform(
                    df, trans_method=trans_method
                )
        else:
            df = self.transformers[i].inverse_transform(df)
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(df, index=self.df_index, columns=self.df_colnames)
        if self.c_trans_n in expanding_transformers:
            # Expanding transformers can alter index length/order, so keep references in sync
            self.df_index = df.index
            self.df_colnames = df.columns
        # df = df.replace([np.inf, -np.inf], 0)
        return df

    def inverse_transform(
        self,
        df,
        trans_method: str = "forecast",
        fillzero: bool = False,
        bounds: bool = False,
        start: int = None,
    ):
        """Undo the madness.

        Args:
            df (pandas.DataFrame or PredictionObject): Datetime Indexed data or
                AutoTS prediction container
            trans_method (str): 'forecast' or 'original' passed through
            fillzero (bool): if inverse returns NaN, fill with zero
            bounds (bool): currently ignores AlignLastValue transform if True (also used in process_components of Cassandra)
        """
        if isinstance(df, PredictionObject):
            prediction = df
            # Inverse the transformations, NULL FILLED IN UPPER/LOWER ONLY
            # forecast inverse MUST come before upper and lower bounds inverse
            if isinstance(prediction.forecast, pd.DataFrame):
                prediction.forecast = self.inverse_transform(
                    prediction.forecast.copy(),
                    trans_method=trans_method,
                    fillzero=fillzero,
                    bounds=bounds,
                    start=start,
                )
            if isinstance(prediction.lower_forecast, pd.DataFrame):
                prediction.lower_forecast = self.inverse_transform(
                    prediction.lower_forecast.copy(),
                    trans_method=trans_method,
                    fillzero=True,
                    bounds=True,
                    start=start,
                )
            if isinstance(prediction.upper_forecast, pd.DataFrame):
                prediction.upper_forecast = self.inverse_transform(
                    prediction.upper_forecast.copy(),
                    trans_method=trans_method,
                    fillzero=True,
                    bounds=True,
                    start=start,
                )
            return prediction

        self.df_index = df.index
        self.df_colnames = df.columns
        # df = df.replace([np.inf, -np.inf], 0)  # .fillna(0)
        try:
            for i in sorted(self.transformations.keys(), reverse=True):
                if start is None or i <= start:
                    df = self._inverse_one(
                        df, i, trans_method=trans_method, bounds=bounds
                    )
        except Exception as e:
            err_str = f"Transformer {self.c_trans_n} failed on inverse"
            if self.verbose >= 1:
                err_str += f" from params {self.fillna} {self.transformation_params} with {repr(e)}"
            raise Exception(err_str) from e

        if fillzero:
            df = df.fillna(0)

        return df


def get_transformer_params(transformer: str = "EmptyTransformer", method: str = None):
    """Retrieve new random params for new Transformers."""
    if transformer in list(have_params.keys()):
        return have_params[transformer].get_new_params(method=method)
    elif transformer == "QuantileTransformer":
        return {
            "output_distribution": random.choices(
                ["uniform", "normal"], [0.8, 0.2], k=1
            )[0],
            "n_quantiles": random.choices(
                ["quarter", "fifth", "tenth", 1000, 100, 20],
                [0.05, 0.05, 0.05, 0.7, 0.1, 0.05],
                k=1,
            )[0],
        }
    else:
        return {}


# dictionary of probabilities for randomly choosen transformers
transformer_dict = {
    None: 0.0,
    "MinMaxScaler": 0.03,
    "PowerTransformer": 0.01,  # is noticeably slower at scale, if not tons
    "QuantileTransformer": 0.03,
    "MaxAbsScaler": 0.03,
    "StandardScaler": 0.04,
    "RobustScaler": 0.03,
    "PCA": 0.01,
    "FastICA": 0.005,
    "Detrend": 0.02,  # slow with some params, but that's handled in get_params
    "RollingMeanTransformer": 0.02,
    "RollingMean100thN": 0.01,  # old
    "DifferencedTransformer": 0.05,
    "SinTrend": 0.01,
    "PctChangeTransformer": 0.01,
    "CumSumTransformer": 0.005,
    "PositiveShift": 0.02,
    "Log": 0.01,
    "IntermittentOccurrence": 0.01,
    "SeasonalDifference": 0.06,
    "cffilter": 0.01,
    "bkfilter": 0.05,
    "convolution_filter": 0.001,
    "ConvolutionFilter": 0.01,
    "HPFilter": 0.01,
    "DatepartRegression": 0.01,
    "ClipOutliers": 0.03,
    "Discretize": 0.01,
    "CenterLastValue": 0.01,
    "ShiftFirstValue": 0.01,
    "Round": 0.02,
    "Slice": 0.02,
    "ScipyFilter": 0.02,
    "STLFilter": 0.01,
    "EWMAFilter": 0.02,
    "MeanDifference": 0.002,
    "BTCD": 0.005,
    "AlignLastValue": 0.2,
    "AnomalyRemoval": 0.03,
    'HolidayTransformer': 0.01,
    'LocalLinearTrend': 0.01,
    'KalmanSmoothing': 0.01,
    'RegressionFilter': 0.01,
    "LevelShiftTransformer": 0.03,
    "CenterSplit": 0.01,
    "FFTFilter": 0.01,
    "FFTDecomposition": 0.005,  # slow: ~3.9s median vs ~0.01s typical
    "ReplaceConstant": 0.02,
    "AlignLastDiff": 0.01,
    "DiffSmoother": 0.005,
    "HistoricValues": 0.01,
    "BKBandpassFilter": 0.01,
    "Constraint": 0.01,  # 52
    "FIRFilter": 0.01,
    "G726Filter": 0.01,
    "G711Scaler": 0.01,
    "ThetaTransformer": 0.01,
    "ChangepointDetector": 0.01,
    "ChangepointDetrend": 0.01,
    "MeanPercentSplitter": 0.01,
    "UpscaleDownscaleTransformer": 0.005,  # Reduced from 0.01 to reduce selection of potentially slow transformer
    "ReconciliationTransformer": 0.01,
    "CointegrationTransformer": 0.01,
}

# and even more, not just removing slow but also less commonly useful ones
# also there should be no 'shared' transformers in this list to make h-ensembles faster
superfast_transformer_dict = {
    None: 0.0,
    "MinMaxScaler": 0.05,
    "MaxAbsScaler": 0.05,
    "StandardScaler": 0.04,
    "RobustScaler": 0.05,
    "Detrend": 0.05,
    "RollingMeanTransformer": 0.02,
    "DifferencedTransformer": 0.05,
    "PositiveShift": 0.02,
    "Log": 0.01,
    "SeasonalDifference": 0.05,
    "bkfilter": 0.05,
    "ClipOutliers": 0.05,
    # "Discretize": 0.01,  # excessive memory use for some of this
    "Slice": 0.02,
    "EWMAFilter": 0.01,
    "AlignLastValue": 0.05,
    "AlignLastDiff": 0.05,
    "HistoricValues": 0.005,  # need to test more
    "CenterSplit": 0.0005,  # need to test more
    "Round": 0.01,
    "CenterLastValue": 0.01,
    "ShiftFirstValue": 0.005,
    "Constraint": 0.005,  # not well tested yet on speed/ram
    "BKBandpassFilter": 0.01,  # seems feasible, untested
    "DiffSmoother": 0.005,  # seems feasible, untested
    # "G726Filter": 0.01,
    # "G711Scaler": 0.01,
    # "FIRFilter": 0.005,  # seems feasible, untested
    # "FFTFilter": 0.01,  # seems feasible, untested
    # "FFTDecomposition": 0.01,  # seems feasible, untested
}
# Split tranformers by type
# filters that remain near original space most of the time
filters = {
    'ScipyFilter': 0.1,
    # "RollingMeanTransformer": 0.1,  # makes for a mess with components if fixed=False
    "EWMAFilter": 0.1,
    "bkfilter": 0.1,
    "Slice": 0.01,  # sorta horizontal filter
    "AlignLastValue": 0.15,
    "KalmanSmoothing": 0.05,
    "ClipOutliers": 0.1,
    "RegressionFilter": 0.005,
    "FFTFilter": 0.01,
    "BKBandpassFilter": 0.005,
    "FIRFilter": 0.01,
    "AnomalyRemoval": 0.01,
    "RollingMeanTransformer": 0.005,
    "cffilter": 0.005,
    "HPFilter": 0.005,
    "RollingMean100thN": 0.005,
    "DiffSmoother": 0.005,
    "convolution_filter": 0.005,
    "ConvolutionFilter": 0.01,
    "G726Filter": 0.02,
}
scalers = {
    "MinMaxScaler": 0.05,
    "MaxAbsScaler": 0.05,
    "StandardScaler": 0.05,
    "RobustScaler": 0.05,
    "Log": 0.03,
    "Discretize": 0.01,
    "QuantileTransformer": 0.1,
    "PowerTransformer": 0.02,
    "PctChangeTransformer": 0.005,
    "CenterLastValue": 0.005,
    "G711Scaler": 0.02,
}
# intended to clean up external regressors
decompositions = {
    "STLFilter": 0.05,
    "Detrend": 0.05,
    "DifferencedTransformer": 0.05,  # not really a decomposition
    "DatepartRegression": 0.05,
    "LocalLinearTrend": 0.03,
    "FFTDecomposition": 0.02,
    "SeasonalDifference": 0.01,
    "CenterSplit": 0.001,
    "HolidayTransformer": 0.01,
    "IntermittentOccurrence": 0.005,
    "PCA": 0.005,
    "ThetaTransformer": 0.005,
    "ChangepointDetector": 0.01,
    "ChangepointDetrend": 0.01,
    "MeanPercentSplitter": 0.01,
}
postprocessing = {
    "Round": 0.1,
    "HistoricValues": 0.1,
    "BKBandpassFilter": 0.02,
    "KalmanSmoothing": 0.001,
    "G726Filter": 0.01,
    "AlignLastDiff": 0.1,
    "AlignLastValue": 0.1,
    "Constraint": 0.1,
    "FIRFilter": 0.01,
}
# transformers that may change the number of columns/index
expanding_transformers = [
    "Slice",
    "FastICA",
    "PCA",
    "CenterSplit",
    "RollingMeanTransformer",
    "LocalLinearTrend",
    "ThetaTransformer",
    "MeanPercentSplitter",
    "UpscaleDownscaleTransformer",
    "ReconciliationTransformer",
    "CointegrationTransformer",
]  # note there is also prob_trans below for preventing reuse of these in one transformer

transformer_class = {}

# probability dictionary of FillNA methods
na_probs = {
    "ffill": 0.4,
    "fake_date": 0.1,
    "rolling_mean": 0.1,
    "rolling_mean_24": 0.1,
    "IterativeImputer": 0.025,  # this parallelizes, uses much memory
    "mean": 0.06,
    "zero": 0.05,
    "ffill_mean_biased": 0.1,
    "median": 0.03,
    None: 0.001,
    "interpolate": 0.4,
    "KNNImputer": 0.02,  # can get a bit slow
    "IterativeImputerExtraTrees": 0.0001,  # and this one is even slower
    # "SeasonalityMotifImputer": 0.005,  # apparently this is too memory hungry at scale
    "SeasonalityMotifImputerLinMix": 0.005,  # apparently this is too memory hungry at scale
    "SeasonalityMotifImputer1K": 0.005,  # apparently this is too memory hungry at scale
    "DatepartRegressionImputer": 0.01,  # also slow
    "seasonal_linear_window_3": 0.01,  # seems fine, but low probability because not well tested yet
    "seasonal_linear": 0.01,
}


def transformer_list_to_dict(transformer_list):
    """Convert various possibilities to dict."""
    if transformer_list in [
        "fast",
        "default",
        "Fast",
        "auto",
        'scalable',
        'fast_no_slice',
        'superfast_no_slice',
        'scalable_no_slice',
    ]:
        # remove any slow transformers
        fast_transformer_dict = transformer_dict.copy()
        # downweight some
        fast_transformer_dict['ReplaceConstant'] = 0.002
        # del fast_transformer_dict["SinTrend"]
        del fast_transformer_dict["FastICA"]
        # del fast_transformer_dict["CointegrationTransformer"]  # might be fine, needs more testing
        del fast_transformer_dict["BTCD"]
        del fast_transformer_dict["LocalLinearTrend"]
        del fast_transformer_dict["KalmanSmoothing"]  # potential kernel/RAM issues
        del fast_transformer_dict[
            "ChangepointDetector"
        ]  # some methods are slow, with tuning this might be fine eventually

    if transformer_list is None:
        transformer_list = "superfast"
    if not transformer_list or transformer_list == "all":
        transformer_list = transformer_dict
    elif transformer_list in ["fast", "default", "Fast", "auto", "fast_no_slice"]:
        transformer_list = fast_transformer_dict
    elif transformer_list in ["superfast", "superfast_no_slice"]:
        transformer_list = superfast_transformer_dict
    elif transformer_list in ["scalable", "scalable_no_slice"]:
        # "scalable" meant to be even smaller than "fast" subset of transformers
        transformer_list = fast_transformer_dict.copy()
        del transformer_list["SinTrend"]  # no observed issues, but for efficiency
        # del transformer_list["HolidayTransformer"]  # improved, should be good enough
        del transformer_list["ReplaceConstant"]
        del transformer_list["ThetaTransformer"]  # just haven't tested it enough yet
    elif transformer_list in ["no_expanding"]:
        transformer_list = {
            x: y
            for x, y in transformer_dict.items()
            if x not in expanding_transformers and x != "Slice"
        }
    elif "no_slice" in transformer_list:
        # slice can be a problem child in some cases, so can remove by adding this
        del transformer_list["Slice"]
    elif transformer_list == "filters":
        transformer_list = filters.copy()
    elif transformer_list == "scalers":
        transformer_list = scalers.copy()
    elif transformer_list == "postprocessing":
        transformer_list = postprocessing.copy()
    elif transformer_list == "decompositions":
        transformer_list = decompositions.copy()

    if isinstance(transformer_list, dict):
        transformer_prob = list(transformer_list.values())
        transformer_list = [*transformer_list]
        # xsx = sum(transformer_prob)
        # if xsx != 1:
        #     transformer_prob = [float(i) / xsx for i in transformer_prob]
    elif isinstance(transformer_list, list):
        trs_len = len(transformer_list)
        transformer_prob = [1 / trs_len] * trs_len
    else:
        raise ValueError("transformer_list alias not recognized.")
    return transformer_list, transformer_prob


def RandomTransform(
    transformer_list: dict = transformer_dict,
    transformer_max_depth: int = 4,
    na_prob_dict: dict = na_probs,
    fast_params: bool = None,
    superfast_params: bool = None,
    traditional_order: bool = False,
    transformer_min_depth: int = 1,
    allow_none: bool = True,
    no_nan_fill: bool = False,
    exclude_fillna: list = None,
):
    """Return a dict of randomly choosen transformation selections.

    BTCD is used as a signal that slow parameters are allowed.

    Args:
        exclude_fillna (list): list of fillna methods to exclude from selection (e.g., ['fake_date'])
    """
    transformer_actual_list, transformer_prob = transformer_list_to_dict(
        transformer_list
    )
    if transformer_max_depth <= 0:
        transformer_max_depth = 0
        transformer_min_depth = 0

    # adjust fast/slow based on Transformers allowed
    if fast_params is None:
        fast_params = True
        slow_flags = ["BTCD"]
        intersects = [i for i in slow_flags if i in transformer_actual_list]
        if intersects:
            fast_params = False
    if superfast_params is None:
        superfast_params = False
        slow_flags = [
            "DatepartRegression",
            "ScipyFilter",
            "QuantileTransformer",
            "KalmanSmoothing",
        ]
        intersects = [i for i in slow_flags if i in transformer_actual_list]
        if not intersects:
            superfast_params = True

    # filter na_probs if Fast
    params_method = None
    if fast_params or superfast_params:
        params_method = "fast"
        throw_away = na_prob_dict.pop("IterativeImputer", None)
        throw_away = df_interpolate.pop("spline", None)  # noqa
        throw_away = na_prob_dict.pop("IterativeImputerExtraTrees", None)  # noqa
        # throw_away = na_prob_dict.pop("SeasonalityMotifImputer1K", None)  # noqa
        # throw_away = na_prob_dict.pop("SeasonalityMotifImputerLinMix", None)  # noqa
        # throw_away = na_prob_dict.pop("SeasonalityMotifImputer", None)  # noqa
        throw_away = na_prob_dict.pop("DatepartRegressionImputer", None)  # noqa
    # in addition to the above, also remove
    if superfast_params:
        params_method = "fast"
        throw_away = na_prob_dict.pop("KNNImputer", None)  # noqa
        throw_away = na_prob_dict.pop("SeasonalityMotifImputer1K", None)  # noqa
        throw_away = na_prob_dict.pop("SeasonalityMotifImputerLinMix", None)  # noqa

    # exclude specific fillna methods if requested
    if exclude_fillna is not None:
        for method in exclude_fillna:
            throw_away = na_prob_dict.pop(method, None)  # noqa

    # clean na_probs dict
    na_probabilities = list(na_prob_dict.values())
    na_probs_list = [*na_prob_dict]
    # sum_nas = sum(na_probabilities)
    # if sum_nas != 1:
    #     na_probabilities = [float(i) / sum_nas for i in na_probabilities]

    # choose FillNA
    if no_nan_fill:
        na_choice = None
    else:
        na_choice = random.choices(na_probs_list, na_probabilities)[0]
        if na_choice == "interpolate":
            na_choice = random.choices(
                list(df_interpolate.keys()), list(df_interpolate.values())
            )[0]

    # choose length of transformers
    num_trans = random.randint(transformer_min_depth, transformer_max_depth)
    # sometimes return no transformation
    if num_trans == 1 and allow_none:
        test = random.choices(["None", "Some"], [0.05, 0.95])[0]
        if test == "None":
            return {
                "fillna": na_choice,
                "transformations": {0: None},
                "transformation_params": {0: {}},
            }
    if traditional_order:
        # handle these not being in TransformerList
        randos = random.choices(transformer_actual_list, transformer_prob, k=4)
        clip = (
            "ClipOutliers" if "ClipOutliers" in transformer_actual_list else randos[0]
        )
        detrend = "Detrend" if "Detrend" in transformer_actual_list else randos[1]
        # formerly Discretize
        discretize = (
            "AlignLastValue"
            if "AlignLastValue" in transformer_actual_list
            else randos[2]
        )
        # create new dictionary in fixed order
        trans = [clip, detrend, randos[3], discretize]
        trans = trans[0:num_trans]
        num_trans = len(trans)
    else:
        trans = random.choices(transformer_actual_list, transformer_prob, k=num_trans)

    # remove duplication of some which scale memory exponentially
    # only allow one of these
    prob_trans = {
        "CenterSplit",
        "RollingMeanTransformer",
        "LocalLinearTrend",
        "ThetaTransformer",
        "MeanPercentSplitter",
        "UpscaleDownscaleTransformer",
    }
    # with all, allow a deep search that repeats these
    if transformer_list not in ["all"]:
        if any(x in prob_trans for x in trans):
            # for loop, only way I saw to do this right now
            seen = False
            result = []
            for item in trans:
                if item in prob_trans:
                    if not seen:
                        seen = True
                        result.append(item)
                else:
                    result.append(item)
            trans = result
            keys = list(range(len(trans)))
        else:
            keys = list(range(num_trans))
    else:
        keys = list(range(num_trans))
    # now get the parameters for the specified transformers
    params = [get_transformer_params(x, method=params_method) for x in trans]
    return {
        "fillna": na_choice,
        "transformations": dict(zip(keys, trans)),
        "transformation_params": dict(zip(keys, params)),
    }


def random_cleaners():
    """Returns transformation params that clean data without shifting."""
    transform_dict = random.choices(
        [
            None,
            "random",
            {
                "fillna": None,
                "transformations": {"0": "EWMAFilter"},
                "transformation_params": {
                    "0": {"span": 7},
                },
            },
            {
                "fillna": None,
                "transformations": {"0": "EWMAFilter"},
                "transformation_params": {
                    "0": {"span": 2},
                },
            },
            {
                "fillna": None,
                "transformations": {"0": "ScipyFilter"},
                "transformation_params": {
                    "0": {
                        'method': 'savgol_filter',
                        'method_args': {
                            'window_length': 31,
                            'polyorder': 3,
                            'deriv': 0,
                            'mode': 'interp',
                        },
                    },
                },
            },
            {
                "fillna": None,
                "transformations": {"0": "ClipOutliers"},
                "transformation_params": {
                    "0": {"method": "clip", "std_threshold": 4},
                },
            },
            {
                "fillna": None,
                "transformations": {"0": "bkfilter"},
                "transformation_params": {"0": {}},
            },
            {
                "fillna": None,
                "transformations": {"0": "Discretize"},
                "transformation_params": {
                    "0": {"discretization": "center", "n_bins": 20},
                },
            },
            {
                "fillna": None,
                "transformations": {"0": "AnomalyRemoval"},
                "transformation_params": {
                    "0": {
                        "method": "zscore",
                        "transform_dict": {
                            "transformations": {0: "DatepartRegression"},
                            "transformation_params": {
                                0: {
                                    "datepart_method": "simple_3",
                                    "regression_model": {
                                        "model": "ElasticNet",
                                        "model_params": {},
                                    },
                                }
                            },
                        },
                        "method_params": {
                            "distribution": "uniform",
                            "alpha": 0.05,
                        },
                    },
                },
            },
        ],
        [0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05],
    )[0]
    if transform_dict == "random":
        transform_dict = RandomTransform(
            transformer_list="scalable",
            transformer_max_depth=2,
            exclude_fillna=['fake_date'],
        )
    return transform_dict
