"""PreprocessingRegression: window regression on every stage of a transform chain.

Each series contributes per-origin window features from the raw (filled) history
and from the output of each transformer stage in turn, so the regressor sees the
same window through several preprocessing ops.
"""

import datetime
import random

import numpy as np
import pandas as pd

from autots.models.base import ModelObject, PredictionObject
from autots.models.sklearn import (
    datepart_model_dict,
    generate_regressor_params,
    retrieve_regressor,
    sklearn_model_dict,
)
from autots.tools.probabilistic import Point_to_Probability
from autots.tools.seasonal import date_part, seasonal_int
from autots.tools.window_functions import sliding_window_view


def stage_is_aligned(stage_df, raw_columns, raw_index):
    """True if a stage output can be windowed alongside the raw history."""
    return (
        isinstance(stage_df, pd.DataFrame)
        and stage_df.shape == (len(raw_index), len(raw_columns))
        and stage_df.columns.equals(raw_columns)
        and stage_df.index.equals(raw_index)
    )


def training_row_positions(n_windows, horizon_steps):
    """(origin, step) pairs in the historical row order: step major, origin minor.

    Origin j is the window ending at row j + window_size - 1; its target for step s
    is row j + window_size - 1 + s, so step s has n_windows - s usable origins.
    """
    steps = np.arange(1, horizon_steps + 1)
    origins_per_step = n_windows - steps
    pair_steps = np.repeat(steps, origins_per_step)
    # origin index restarts at 0 for every step
    offsets = np.repeat(np.cumsum(origins_per_step) - origins_per_step, origins_per_step)
    pair_origins = np.arange(pair_steps.size) - offsets
    return pair_origins, pair_steps


def sample_training_rows(n_pairs, n_series, max_rows, keep_rows, random_seed):
    """Row ids (pair * n_series + series) to train on, in ascending order.

    None means use every row. keep_rows are always included (the most recent
    origin), the rest of the budget is a uniform random draw.
    """
    total = n_pairs * n_series
    if max_rows is None or total <= max_rows:
        return None
    max_rows = max(int(max_rows), 1)
    keep_rows = np.asarray(keep_rows, dtype=np.int64)
    rng = np.random.default_rng(random_seed)
    if keep_rows.size >= max_rows:
        return np.sort(rng.choice(keep_rows, size=max_rows, replace=False))
    candidates = np.ones(total, dtype=bool)
    candidates[keep_rows] = False
    candidate_ids = np.flatnonzero(candidates)
    drawn = rng.choice(candidate_ids, size=max_rows - keep_rows.size, replace=False)
    return np.sort(np.concatenate([keep_rows, drawn]))


def gather_window_features(stage_windows, origins, series):
    """Copy only the selected windows: (rows, n_stages * window_size), stage major."""
    selected = stage_windows[origins, series]  # (rows, n_stages, window_size)
    return selected.reshape(selected.shape[0], -1)


class PreprocessingRegression(ModelObject):
    """Regression on windows of the raw series and of each transformer stage.

    Args:
        name (str): String to identify class
        frequency (str): String alias of datetime index frequency or else 'infer'
        prediction_interval (float): Confidence interval for probabilistic forecast
        window_size (int): history rows per stage in each feature window
        transformation_dict (dict): GeneralTransformer params whose stages become features
        max_history (int): only the most recent rows are used to fit stages and windows
        one_step (bool): recursive 1-step model if True, else one direct model with the step as a feature
        processed_y (bool): target is the last stage before any expanding transformer, inverted back after predict
        max_windows (int): cap on training rows (series x origin x step); None for no cap
    """

    def __init__(
        self,
        name: str = "PreprocessingRegression",
        frequency: str = 'infer',
        prediction_interval: float = 0.9,
        holiday_country: str = 'US',
        random_seed: int = 2023,
        verbose: int = 0,
        window_size: int = 10,
        regression_model: dict = {
            "model": 'RandomForest',
            "model_params": {},
        },
        transformation_dict=None,
        max_history: int = None,
        one_step: bool = False,
        processed_y: bool = False,
        normalize_window: bool = False,
        datepart_method: str = "common_fourier",
        forecast_length: int = 28,
        regression_type: str = None,
        max_windows: int = None,
        n_jobs: int = -1,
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
        self.regression_model = regression_model
        self.window_size = abs(int(window_size))
        self.max_history = max_history
        self.one_step = one_step
        self.processed_y = processed_y
        self.transformation_dict = transformation_dict
        self.datepart_method = datepart_method
        self.normalize_window = normalize_window
        self.forecast_length = forecast_length
        self.max_windows = max_windows

    # ---- stage chain -------------------------------------------------------

    def _trim_history(self, df, fitting):
        """Fill, apply Slice stages and max_history; returns the raw history used."""
        transformer = self.transformer_object
        df = transformer._first_fit(df)
        for key in self.slice_keys:
            if fitting:
                df = transformer._fit_one(df, key)
            else:
                df = transformer.transformers[key].transform(df)
        max_history = 0 if self.max_history is None else abs(int(self.max_history))
        if max_history:
            df = df.iloc[-max_history:]
        # stage transformers rebuild non-DataFrame output from these references
        transformer.df_index = df.index
        transformer.df_colnames = df.columns
        return df

    def _fit_stages(self, raw):
        """Fit stages in order until the first unaligned one; returns stage outputs.

        Shape alone decides which stages become features: a shape-preserving stage
        listed in expanding_transformers (RollingMeanTransformer) is still a usable
        feature. Name only limits the processed_y target, chosen in fit.
        """
        transformer = self.transformer_object
        stage_outputs = []
        self.aligned_keys = []
        current = raw
        for key in self.chain_keys:
            current = transformer._fit_one(current, key)
            if not stage_is_aligned(current, raw.columns, raw.index):
                break
            self.aligned_keys.append(key)
            stage_outputs.append(current)
        return stage_outputs

    def _transform_stages(self, raw):
        """Stage outputs for new raw history using the already fitted stages."""
        transformer = self.transformer_object
        transformer.df_index = raw.index
        transformer.df_colnames = raw.columns
        stage_outputs = []
        current = raw
        for key in self.aligned_keys:
            current = transformer._transform_one(current, key)
            stage_outputs.append(current)
        return stage_outputs

    def _stage_windows(self, raw, stage_outputs):
        """Zero-copy (n_windows, n_series, n_stages, window_size) view."""
        stacked = np.stack(
            [raw.to_numpy(dtype=float)]
            + [stage.to_numpy(dtype=float) for stage in stage_outputs],
            axis=2,
        )
        return sliding_window_view(stacked, window_shape=(self.window_size,), axis=0)

    def _construct_extras(self, df_index, future_regressor, lock_columns=False):
        """Per-timestamp exogenous features (rows, n_extras), shared by all series."""
        parts = []
        if self.datepart_method is not None:
            if lock_columns:
                date_parts = date_part(df_index, method=self.datepart_method)
            else:
                # a short forecast index cannot infer its frequency
                lead_in = self.history_df.index[-50:].difference(df_index)
                date_parts = date_part(
                    lead_in.append(df_index), method=self.datepart_method
                ).iloc[len(lead_in) :]
            parts.append(date_parts)
        if future_regressor is not None and (
            self.regression_type in ["User", "user"] or self.datepart_method is not None
        ):
            if isinstance(future_regressor, pd.Series):
                future_regressor = future_regressor.to_frame()
            parts.append(future_regressor.reindex(df_index))
        if not parts:
            return None
        extras = pd.concat(parts, axis=1)
        extras.columns = [str(col) for col in extras.columns]
        if lock_columns:
            self.extras_columns = extras.columns
        else:
            # must not silently reorder or NaN-fill model inputs
            missing = self.extras_columns.difference(extras.columns)
            if len(missing) > 0:
                raise ValueError(
                    f"PreprocessingRegression predict is missing features {list(missing)[:5]}"
                )
            extras = extras[self.extras_columns]
        return extras.to_numpy(dtype=float)

    # ---- fit -------------------------------------------------------------

    def fit(self, df, future_regressor=None):
        """Train algorithm given data supplied.

        Args:
            df (pandas.DataFrame): Datetime Indexed
        """
        self.fit_data(df)
        if self.regression_type in ["User", "user"] and future_regressor is None:
            raise ValueError("regression_type='User' but no future_regressor passed")
        if self.transformation_dict is None:
            raise ValueError(
                "transformation_dict cannot be None with PreprocessingRegression"
            )
        # avoid circular imports
        from autots.tools.transform import GeneralTransformer, expanding_transformers

        self.expanding_names = set(expanding_transformers)
        self.extras_columns = None
        self.transformer_object = GeneralTransformer(
            n_jobs=self.n_jobs,
            holiday_country=self.holiday_country,
            verbose=self.verbose,
            random_seed=self.random_seed,
            forecast_length=self.forecast_length,
            **self.transformation_dict,
        )
        all_keys = sorted(self.transformer_object.transformations.keys())
        names = self.transformer_object.transformations
        self.slice_keys = [key for key in all_keys if names[key] == "Slice"]
        self.chain_keys = [key for key in all_keys if names[key] != "Slice"]

        raw = self._trim_history(df, fitting=True)
        history_rows = raw.shape[0]
        if history_rows < 2:
            raise ValueError("PreprocessingRegression requires at least two observations")
        # one training window needs window_size + target rows
        max_window = max(1, history_rows - (1 if self.one_step else self.forecast_length))
        if self.window_size > max_window:
            if self.verbose > 0:
                print(
                    f"PreprocessingRegression window_size {self.window_size} exceeds "
                    f"what {history_rows} observations allow, reduced to {max_window}"
                )
            self.window_size = max_window
            self.last_window = self.last_window.tail(self.window_size)

        stage_outputs = self._fit_stages(raw)
        if self.verbose > 0 and len(self.aligned_keys) < len(self.chain_keys):
            print(
                f"PreprocessingRegression uses stages {self.aligned_keys} of "
                f"{self.chain_keys}; later stages change shape and are not used"
            )
        # with processed_y the target lives in the space of the last stage before any
        # expanding transformer: inverting a forecast back through those is unreliable
        names = self.transformer_object.transformations
        n_target_stages = 0
        for key in self.aligned_keys:
            if names[key] in self.expanding_names:
                break
            n_target_stages += 1
        self.target_stage_key = (
            self.aligned_keys[n_target_stages - 1]
            if (self.processed_y and n_target_stages > 0)
            else None
        )
        target = (
            stage_outputs[n_target_stages - 1]
            if self.target_stage_key is not None
            else raw
        )
        self.history_df = raw

        stage_windows = self._stage_windows(raw, stage_outputs)
        n_windows, n_series = stage_windows.shape[0], stage_windows.shape[1]
        horizon_steps = 1 if self.one_step else min(self.forecast_length, n_windows - 1)
        pair_origins, pair_steps = training_row_positions(n_windows, horizon_steps)

        # most recent origin: step 1 from the window ending one row before the end
        latest_pair = np.flatnonzero((pair_steps == 1) & (pair_origins == n_windows - 2))
        keep_rows = (latest_pair[:, None] * n_series + np.arange(n_series)).ravel()
        row_ids = sample_training_rows(
            pair_origins.size, n_series, self.max_windows, keep_rows, self.random_seed
        )
        if row_ids is None:
            pair_idx = np.repeat(np.arange(pair_origins.size), n_series)
            series_idx = np.tile(np.arange(n_series), pair_origins.size)
        else:
            pair_idx, series_idx = np.divmod(row_ids, n_series)
        origins = pair_origins[pair_idx]
        steps = pair_steps[pair_idx]
        target_rows = origins + self.window_size - 1 + steps

        extras = self._construct_extras(raw.index, future_regressor, lock_columns=True)
        n_window_features = stage_windows.shape[2] * self.window_size
        n_extras = 0 if extras is None else extras.shape[1]
        n_features = n_window_features + n_extras + (0 if self.one_step else 1)
        X = np.empty((origins.size, n_features), dtype=float)
        X[:, :n_window_features] = gather_window_features(
            stage_windows, origins, series_idx
        )
        if extras is not None:
            X[:, n_window_features : n_window_features + n_extras] = extras[target_rows]
        if not self.one_step:
            X[:, -1] = steps
        Y = target.to_numpy(dtype=float)[target_rows, series_idx]

        # leading NaN from differencing-type stages cannot be trained on
        finite_rows = np.isfinite(X).all(axis=1) & np.isfinite(Y)
        if not finite_rows.all():
            X, Y = X[finite_rows], Y[finite_rows]
        self.X, self.Y = X, Y
        if self.X.shape[0] == 0:
            raise ValueError("PreprocessingRegression has no finite training rows")

        # predict reuses the exact training features of the final window
        self.last_feature_window = gather_window_features(
            stage_windows,
            np.full(n_series, n_windows - 1),
            np.arange(n_series),
        )
        self.model = retrieve_regressor(
            regression_model=self.regression_model,
            verbose=self.verbose,
            verbose_bool=self.verbose_bool,
            random_seed=self.random_seed,
            n_jobs=self.n_jobs,
            multioutput=False,
        )
        if self.normalize_window:
            self.X = self._base_scaler(self.X)
        self.model = self.model.fit(self.X, self.Y)
        self.fit_runtime = datetime.datetime.now() - self.startTime
        return self

    def _base_scaler(self, X):
        self.scaler_mean = np.mean(X, axis=0)
        self.scaler_std = np.std(X, axis=0)
        # Short histories can provide just one training example per series.
        self.scaler_std[self.scaler_std == 0] = 1
        return (X - self.scaler_mean) / self.scaler_std

    def _scale(self, X):
        return (X - self.scaler_mean) / self.scaler_std

    def fit_data(self, df, future_regressor=None):
        df = self.basic_profile(df)
        self.last_window = df.tail(self.window_size)
        return self

    # ---- predict -----------------------------------------------------------

    def _latest_feature_window(self, raw):
        stage_windows = self._stage_windows(raw, self._transform_stages(raw))
        n_series = stage_windows.shape[1]
        return gather_window_features(
            stage_windows,
            np.full(n_series, stage_windows.shape[0] - 1),
            np.arange(n_series),
        )

    def _predict_rows(self, window_features, extras_rows, steps):
        parts = [window_features]
        if extras_rows is not None:
            parts.append(extras_rows)
        if steps is not None:
            parts.append(steps.reshape(-1, 1).astype(float))
        X = np.concatenate(parts, axis=1)
        if self.normalize_window:
            X = self._scale(X)
        return np.asarray(self.model.predict(X), dtype=float)

    def _invert_target(self, df):
        if self.target_stage_key is None:
            return df
        return self.transformer_object.inverse_transform(
            df, start=self.target_stage_key
        )

    def predict(
        self,
        forecast_length: int = None,
        future_regressor=None,
        just_point_forecast: bool = False,
        df=None,
    ):
        """Generate forecast data immediately following dates of .fit().

        Args:
            forecast_length (int): Number of periods of data to forecast ahead
            future_regressor (pd.DataFrame): regressor values for the forecast dates
            just_point_forecast (bool): If True, return a pandas.DataFrame of just point forecasts
            df (pd.DataFrame): new history to forecast from with the fitted model

        Returns:
            Either a PredictionObject of forecasts and metadata, or
            if just_point_forecast == True, a dataframe of point forecasts
        """
        predictStartTime = datetime.datetime.now()
        if df is not None:
            self.fit_data(df)
            self.history_df = self._trim_history(df, fitting=False)
            if not self.one_step:
                self.last_feature_window = self._latest_feature_window(
                    self.history_df
                )
        if forecast_length is None:
            forecast_length = self.forecast_length
        if int(forecast_length) > int(self.forecast_length) and not self.one_step:
            print("Regression must be refit to change forecast length!")
        index = self.create_forecast_index(forecast_length=forecast_length)
        n_series = self.train_shape[1]
        # built on the whole forecast index: date parts of a 1-row index cannot
        # infer frequency and change width (common_fourier)
        extras = self._construct_extras(index, future_regressor)

        if self.one_step:
            history = self.history_df
            raw_steps, processed_steps = [], []
            for step in range(forecast_length):
                window_features = self._latest_feature_window(history)
                extras_rows = (
                    None
                    if extras is None
                    else np.repeat(extras[step : step + 1], n_series, axis=0)
                )
                values = self._predict_rows(window_features, extras_rows, None)
                step_df = pd.DataFrame(
                    values.reshape(1, -1),
                    index=index[step : step + 1],
                    columns=self.column_names,
                )
                if self.target_stage_key is not None:
                    # difference-type inverses must see the whole path so far
                    processed_steps.append(step_df)
                    step_df = self._invert_target(pd.concat(processed_steps)).iloc[-1:]
                raw_steps.append(step_df)
                history = pd.concat([history, step_df], axis=0)
            forecast = pd.concat(raw_steps, axis=0)
        else:
            window_features = np.tile(self.last_feature_window, (forecast_length, 1))
            extras_rows = None if extras is None else np.repeat(extras, n_series, axis=0)
            steps = np.repeat(np.arange(1, forecast_length + 1), n_series)
            values = self._predict_rows(window_features, extras_rows, steps)
            forecast = pd.DataFrame(
                values.reshape(forecast_length, n_series),
                index=index,
                columns=self.column_names,
            )
            forecast = self._invert_target(forecast)

        if just_point_forecast:
            return forecast
        upper_forecast, lower_forecast = Point_to_Probability(
            self.last_window,
            forecast,
            prediction_interval=self.prediction_interval,
            method='inferred_normal',
        )
        predict_runtime = datetime.datetime.now() - predictStartTime
        return PredictionObject(
            model_name=self.name,
            forecast_length=forecast_length,
            forecast_index=forecast.index,
            forecast_columns=forecast.columns,
            lower_forecast=lower_forecast,
            forecast=forecast,
            upper_forecast=upper_forecast,
            prediction_interval=self.prediction_interval,
            predict_runtime=predict_runtime,
            fit_runtime=self.fit_runtime,
            model_parameters=self.get_params(),
        )

    def get_new_params(self, method: str = 'random'):
        """Return dict of new parameters for parameter tuning."""
        wnd_sz_choice = random.choice([5, 10, 20, seasonal_int()])
        if method != "deep":
            wnd_sz_choice = wnd_sz_choice if wnd_sz_choice < 91 else 90
        if method == "fast":
            model_dict = datepart_model_dict
        else:
            model_dict = sklearn_model_dict
        model_choice = generate_regressor_params(model_dict=model_dict, method=method)
        if "regressor" in method:
            regression_type_choice = "User"
        else:
            regression_type_choice = random.choices([None, "User"], weights=[0.8, 0.2])[
                0
            ]
        normalize_window_choice = random.choices([True, False], [0.1, 0.9])[0]
        datepart_choice = random.choices(
            [
                "recurring",
                "simple",
                "expanded",
                "simple_2",
                "simple_binarized",
                "expanded_binarized",
                'common_fourier',
            ],
            [0.4, 0.3, 0.3, 0.3, 0.4, 0.05, 0.05],
        )[0]
        # direct + processed target is the only mode that beat WindowRegression
        one_step_choice, processed_y_choice = random.choices(
            [(False, True), (True, True), (False, False), (True, False)],
            [0.89, 0.03, 0.05, 0.03],
        )[0]
        return {
            'window_size': wnd_sz_choice,
            'max_history': random.choices([None, 1000], [0.5, 0.5])[0],
            'one_step': one_step_choice,
            'normalize_window': normalize_window_choice,
            'processed_y': processed_y_choice,
            'max_windows': random.choices(
                [None, 1_000_000, 400_000], [0.25, 0.5, 0.25]
            )[0],
            'transformation_dict': None,  # assume this passed via AutoTS transformer dict
            'datepart_method': datepart_choice,
            'regression_type': regression_type_choice,
            'regression_model': model_choice,
        }

    def get_params(self):
        """Return dict of current parameters."""
        return {
            'window_size': self.window_size,
            'max_history': self.max_history,
            'one_step': self.one_step,
            'normalize_window': self.normalize_window,
            'processed_y': self.processed_y,
            'max_windows': self.max_windows,
            'transformation_dict': self.transformation_dict,
            'datepart_method': self.datepart_method,
            'regression_type': self.regression_type,
            'regression_model': self.regression_model,
        }
