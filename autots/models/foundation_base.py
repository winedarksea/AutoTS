"""Shared logic for pretrained (zero-shot) time series foundation models.

Backends (Chronos, Timestral) only implement `_load_backend` and
`_infer_quantiles`. Everything AutoTS-specific lives here: context storage,
regressor alignment, per-series isolation of empty columns, quantile to
interval conversion, and the loaded-weights cache.

No torch or backend import happens at module import time, so the classes can be
constructed and `get_new_params` called without the optional dependencies.
"""

import datetime
import random
from collections import OrderedDict

import numpy as np
import pandas as pd

from autots.models.base import ModelObject, PredictionObject
from autots.tools.torch_device import select_torch_device

USER_REGRESSION_TYPES = ("User", "user", True)

# AutoTS refits every candidate on every validation window, and reloading
# 20-800 MB of weights per fit would dominate runtime. A random search draws
# several checkpoints before any validation runs, so a small entry cap thrashes
# (measured: 17 loads for 6 checkpoints with 2 slots). Budget by weight bytes.
_PIPELINE_CACHE = OrderedDict()
PIPELINE_CACHE_MAX_BYTES = 2 * 1024**3


def _pipeline_weight_bytes(pipeline):
    """Approximate parameter memory of a loaded pipeline; 0 if unknown."""
    model = getattr(pipeline, "model", None)
    try:
        return int(sum(p.numel() * p.element_size() for p in model.parameters()))
    except Exception:
        return 0


def get_cached_pipeline(cache_key, loader):
    """Return a loaded backend pipeline for `cache_key`, calling `loader()` on a miss.

    Least recently used entries are evicted past PIPELINE_CACHE_MAX_BYTES; the
    newest entry is always kept even if it alone exceeds the budget.
    """
    if cache_key in _PIPELINE_CACHE:
        _PIPELINE_CACHE.move_to_end(cache_key)
        return _PIPELINE_CACHE[cache_key][0]
    pipeline = loader()
    _PIPELINE_CACHE[cache_key] = (pipeline, _pipeline_weight_bytes(pipeline))
    while len(_PIPELINE_CACHE) > 1 and (
        sum(entry[1] for entry in _PIPELINE_CACHE.values()) > PIPELINE_CACHE_MAX_BYTES
    ):
        _PIPELINE_CACHE.popitem(last=False)
    return pipeline


def clear_pipeline_cache():
    """Drop all cached backend pipelines (frees model weights)."""
    _PIPELINE_CACHE.clear()


def interpolate_quantile_level(quantile_levels, quantile_array, level):
    """Linearly interpolate `quantile_array[..., Q]` at probability `level`.

    Levels outside the available range clip to the outermost quantile.
    """
    levels = np.asarray(quantile_levels, dtype=float)
    level = float(np.clip(level, levels[0], levels[-1]))
    upper_idx = int(np.clip(np.searchsorted(levels, level), 1, len(levels) - 1))
    lower_idx = upper_idx - 1
    span = levels[upper_idx] - levels[lower_idx]
    weight = 0.0 if span <= 0 else (level - levels[lower_idx]) / span
    return (
        quantile_array[..., lower_idx] * (1.0 - weight)
        + quantile_array[..., upper_idx] * weight
    )


def quantiles_to_prediction_interval(
    quantile_levels, quantile_array, prediction_interval
):
    """Point forecast plus central interval from quantile forecasts.

    Uses the central convention (0.9 -> q0.05 / q0.95) enforced across AutoTS.

    Args:
        quantile_levels (list): increasing probability levels of the last axis
        quantile_array (np.ndarray): [..., Q] quantile forecasts
        prediction_interval (float): central coverage, e.g. 0.9

    Returns:
        (point, lower, upper) arrays shaped quantile_array.shape[:-1]
    """
    # sort along Q so interpolation is monotone even if a backend crosses quantiles
    quantile_array = np.sort(quantile_array, axis=-1)
    tail = (1.0 - float(prediction_interval)) / 2.0
    point = interpolate_quantile_level(quantile_levels, quantile_array, 0.5)
    lower = interpolate_quantile_level(quantile_levels, quantile_array, tail)
    upper = interpolate_quantile_level(quantile_levels, quantile_array, 1.0 - tail)
    return point, lower, upper


def wide_to_context_array(values, joint_series=False):
    """Convert wide values (T, n_series) to a backend context array.

    Independent mode gives (n_series, 1, T): each series is its own batch item.
    Joint mode gives (1, n_series, T): all series are variates of one item, so
    the model can share information across them. NaN passes through; both
    backends treat NaN as missing (no backfill padding).
    """
    series_by_time = np.asarray(values, dtype=np.float32).T
    if joint_series:
        return series_by_time[None, :, :]
    return series_by_time[:, None, :]


def build_known_covariates(regressor_train, regressor_future):
    """Stack fit-time and predict-time regressors into (C, T + H) known covariates."""
    full = np.concatenate(
        [np.asarray(regressor_train, dtype=float), np.asarray(regressor_future, dtype=float)],
        axis=0,
    )
    full = pd.DataFrame(full).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
    return full.T


class FoundationModelBase(ModelObject):
    """Base for pretrained zero-shot forecasters. Fit only stores context.

    Args:
        checkpoint (str): alias from the subclass `checkpoint_aliases`, or a hub repo id / local path
        context_length (int): most recent observations given to the model; main speed lever
        regression_type (str): 'User' passes future_regressor as known-future covariates
        joint_series (bool): forecast all series jointly as variates of one item (experimental)
        device (str): torch device; None picks cuda > (mps if supported) > cpu
        batch_size (int): series per forward pass in independent mode
        cache_dir (str): Hugging Face cache dir override; None uses HF_HOME default
    """

    checkpoint_aliases = {}
    default_checkpoint = None

    def __init__(
        self,
        name: str = "FoundationModel",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        holiday_country: str = 'US',
        random_seed: int = 2024,
        verbose: int = 0,
        n_jobs: int = 1,
        forecast_length: int = 14,
        regression_type: str = None,
        checkpoint: str = None,
        context_length: int = 2048,
        joint_series: bool = False,
        device: str = None,
        batch_size: int = 256,
        cache_dir: str = None,
        **kwargs,
    ):
        ModelObject.__init__(
            self,
            name,
            frequency,
            prediction_interval,
            holiday_country=holiday_country,
            random_seed=random_seed,
            regression_type=regression_type,
            verbose=verbose,
            n_jobs=n_jobs,
        )
        self.forecast_length = forecast_length
        self.checkpoint = checkpoint if checkpoint is not None else self.default_checkpoint
        self.context_length = int(context_length)
        self.joint_series = bool(joint_series)
        self.device = device
        self.batch_size = int(batch_size)
        self.cache_dir = cache_dir

    # ---- backend interface ----
    def _supports_mps(self):
        return False

    def _load_backend(self, repo_id, device):
        raise NotImplementedError

    def _infer_quantiles(self, pipeline, context, prediction_length, known_covariates):
        """Return (quantile_levels, array[B, V, H, Q]) for context (B, V, T).

        known_covariates is (B, C, T + H) or None.
        """
        raise NotImplementedError

    # ---- shared logic ----
    def resolve_checkpoint(self):
        return self.checkpoint_aliases.get(self.checkpoint, self.checkpoint)

    def resolve_device(self):
        if self.device is not None:
            return self.device
        return select_torch_device(allow_mps=self._supports_mps())

    def get_pipeline(self):
        repo_id = self.resolve_checkpoint()
        device = self.resolve_device()
        cache_key = (type(self).__name__, repo_id, str(device), str(self.cache_dir))
        return get_cached_pipeline(cache_key, lambda: self._load_backend(repo_id, device))

    def fit(self, df, future_regressor=None, **kwargs):
        """Store the most recent context; no weights are trained."""
        df = self.basic_profile(df)
        self.context_df = df.iloc[-self.context_length :]
        self.regressor_context = None
        if self.regression_type in USER_REGRESSION_TYPES:
            if future_regressor is None:
                raise ValueError(
                    f"regression_type='User' but no future_regressor passed to {self.name}"
                )
            regr = future_regressor
            if isinstance(regr, pd.Series):
                regr = regr.to_frame()
            self.regressor_context = regr.reindex(self.context_df.index)
        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def fit_data(self, df, future_regressor=None):
        """Update the stored context with new data (equivalent to fit here)."""
        return self.fit(df, future_regressor=future_regressor)

    def _known_covariates(self, forecast_length, future_regressor):
        if self.regressor_context is None:
            return None
        if future_regressor is None:
            raise ValueError(f"{self.name} was fit with a regressor; predict needs future_regressor")
        if isinstance(future_regressor, pd.Series):
            future_regressor = future_regressor.to_frame()
        future_values = future_regressor.to_numpy()[:forecast_length]
        if future_values.shape[0] < forecast_length:
            raise ValueError(
                f"future_regressor has {future_values.shape[0]} rows, forecast_length is {forecast_length}"
            )
        return build_known_covariates(self.regressor_context.to_numpy(), future_values)

    def _forecast_quantiles(self, values, forecast_length, known_covariates):
        """Run the backend over valid series; returns (levels, array[n_series, H, Q])."""
        pipeline = self.get_pipeline()
        context = wide_to_context_array(values, joint_series=self.joint_series)
        batch_starts = [0] if self.joint_series else range(0, context.shape[0], self.batch_size)
        levels, chunks = None, []
        for start in batch_starts:
            chunk = context if self.joint_series else context[start : start + self.batch_size]
            chunk_cov = None
            if known_covariates is not None:
                # regressors are shared, so broadcast them to every batch item
                chunk_cov = np.broadcast_to(
                    known_covariates, (chunk.shape[0],) + known_covariates.shape
                ).copy()
            levels, quantiles = self._infer_quantiles(
                pipeline, chunk, forecast_length, chunk_cov
            )
            quantiles = np.asarray(quantiles, dtype=float)
            chunks.append(quantiles.reshape(-1, forecast_length, quantiles.shape[-1]))
        return list(levels), np.concatenate(chunks, axis=0)

    def predict(
        self,
        forecast_length: int = None,
        future_regressor=None,
        just_point_forecast: bool = False,
        **kwargs,
    ):
        predict_start_time = datetime.datetime.now()
        if forecast_length is None:
            forecast_length = self.forecast_length
        forecast_index = self.create_forecast_index(forecast_length=forecast_length)
        known_covariates = self._known_covariates(forecast_length, future_regressor)

        values = self.context_df.to_numpy(dtype=float)
        # a series with no observations is isolated: NaN output, never sent to the model
        # (Chronos-2 returns garbage of ~1e7 for an all-NaN context)
        valid_series = np.isfinite(values).any(axis=0)
        n_series = values.shape[1]
        point = np.full((forecast_length, n_series), np.nan)
        lower = point.copy()
        upper = point.copy()
        if valid_series.any():
            levels, quantile_array = self._forecast_quantiles(
                values[:, valid_series], forecast_length, known_covariates
            )
            series_point, series_lower, series_upper = quantiles_to_prediction_interval(
                levels, quantile_array, self.prediction_interval
            )
            point[:, valid_series] = series_point.T
            lower[:, valid_series] = series_lower.T
            upper[:, valid_series] = series_upper.T

        forecast = pd.DataFrame(point, index=forecast_index, columns=self.column_names)
        if just_point_forecast:
            return forecast
        lower_forecast = pd.DataFrame(lower, index=forecast_index, columns=self.column_names)
        upper_forecast = pd.DataFrame(upper, index=forecast_index, columns=self.column_names)
        return PredictionObject(
            model_name=self.name,
            forecast_length=forecast_length,
            forecast_index=forecast_index,
            forecast_columns=forecast.columns,
            lower_forecast=lower_forecast,
            forecast=forecast,
            upper_forecast=upper_forecast,
            prediction_interval=self.prediction_interval,
            predict_runtime=datetime.datetime.now() - predict_start_time,
            fit_runtime=self.fit_runtime,
            model_parameters=self.get_params(),
        )

    def get_params(self):
        return {
            "checkpoint": self.checkpoint,
            "context_length": self.context_length,
            "regression_type": self.regression_type,
            "joint_series": self.joint_series,
        }

    @staticmethod
    def _regression_type_choice(method):
        if "regressor" in method:
            return "User"
        return random.choices([None, "User"], [0.8, 0.2])[0]
