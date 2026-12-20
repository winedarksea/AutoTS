# -*- coding: utf-8 -*-
"""SeasonalityMixin for TimeSeriesFeatureDetector."""

import numpy as np
import pandas as pd
import copy
import warnings
from autots.tools.transform import DatepartRegressionTransformer
from autots.tools.seasonal import (
    date_part,
    build_adaptive_fourier_features,
    observation_positions,
    fourier_series,
)
from autots.tools.fft import FFT


class SeasonalityMixin:
    """Mixin providing seasonality fitting, strength estimation, and changepoint detection."""

    def _final_seasonality_fit(
        self, df_work, rough_residual, rough_seasonality, level_shift_dates=None
    ):
        """
        Fit final seasonality model including holiday effects.

        Fits on original data (df_work) with only anomalies removed.
        This ensures final seasonality captures the full seasonal pattern,
        and holidays are fit simultaneously as regressors. ``level_shift_dates``
        ({series: [dates]}) adds steps to the trend prior removed before fitting.

        Returns
        -------
        tuple
            (final_residual, final_seasonality, seasonality_strength, holiday_component,
             holiday_coefficients, holiday_splash_impacts)
        """
        # Remove anomalies from df_work, filling them in rough-residual space so a
        # filled point keeps its own day's seasonality rather than a neighbour's.
        df_without_anomalies = self._remove_anomalies_in_residual_space(
            df_work, rough_seasonality
        )

        # Fit final seasonality on original data (with anomalies removed)
        # Holiday effects are captured as regressors during this fit
        (
            final_residual,
            final_seasonality,
            seasonality_strength,
            self.seasonality_model,
            holiday_component_scaled,
            holiday_coefficients,
            holiday_splash_impacts_scaled,
        ) = self._fit_final_seasonality(
            df_without_anomalies,
            self._holiday_regressors_temp,
            level_shift_dates=level_shift_dates,
        )

        return (
            final_residual,
            final_seasonality,
            seasonality_strength,
            holiday_component_scaled,
            holiday_coefficients,
            holiday_splash_impacts_scaled,
        )

    @staticmethod
    def _common_fourier_periods(index):
        """Periods, in observations, that 'common_fourier' already fits at full order.

        Mirrors the frequency branches of ``date_part(method='common_fourier')``.
        Monthly and slower data get none: its 3-harmonic yearly term is too coarse
        to stand in for a strong detected yearly cycle.
        """
        if len(index) < 2:
            return np.array([])
        span_days = (index.max() - index.min()) / pd.Timedelta(days=1)
        seasonal_ratio = (int(span_days) + 1) / len(index)
        if seasonal_ratio < 0.75:
            generic_days = (1, 7, 365.25)
        elif seasonal_ratio < 3.5:
            generic_days = (7, 365.25)
        elif seasonal_ratio < 12:
            generic_days = (28, 365.25)
        else:
            return np.array([])
        # mean, not median, step: business days are 5 per 7 calendar days
        observations_per_day = (len(index) - 1) / max(span_days, 1e-12)
        return np.array(generic_days) * observations_per_day

    @staticmethod
    def _refine_detected_periods(values, detected, generic_periods):
        """Refine every FFT period past bin resolution and drop duplicates.

        Peaks that refine onto one period, or (when alone) onto a period
        'common_fourier' already covers, only add variance.
        """
        # a quarter of FFT resolution, in frequency as that is what is uniform
        tolerance = 0.25 / len(values)
        refined = []
        for period, strength in detected:
            period = FFT.refine_period(values, period)
            if all(abs(1 / period - 1 / kept) >= tolerance for kept, _ in refined):
                refined.append((period, strength))
        if len(refined) == 1:
            frequency = 1 / refined[0][0]
            if np.any(np.abs(frequency - 1 / generic_periods) < tolerance):
                return []
        return refined

    def _fit_final_seasonality(
        self, df, holiday_regressors=None, level_shift_dates=None
    ):
        """
        Fit final seasonality model and decompose holiday effects.

        Returns
        -------
        tuple
            (residual, seasonal_component, strength, model, holiday_component, holiday_coefficients, holiday_splash_impacts)
        """
        regressor = None
        holiday_columns = []
        if holiday_regressors is not None and not holiday_regressors.empty:
            regressor = holiday_regressors.reindex(df.index).fillna(0.0)
            holiday_columns = list(regressor.columns)

        seasonality_params = copy.deepcopy(self.seasonality_params)

        # Seasonal regressors fit on raw data absorb a trend as a yearly sawtooth
        # (whose Jan 1 step then shows up as a fake level shift). Remove a linear
        # trend estimated jointly with seasonal terms first; it is added back to
        # the residual below so trend detection still owns it.
        trend_prior_override = getattr(self, '_trend_prior_override', None)
        if trend_prior_override is not None:
            # Backfit pass: seed with the previous pass's trend + level shifts.
            trend_prior = trend_prior_override.reindex(
                index=df.index, columns=df.columns
            ).fillna(0.0)
        elif (
            self._uses_joint_trend() and self._joint_trend_settings()['seasonal_prior']
        ):
            trend_prior = self._joint_seasonal_trend_prior(df)
        elif getattr(self, 'seasonality_trend_prior', True):
            trend_prior = self._estimate_seasonality_adjusted_trend(
                df, level_shift_dates
            )
        else:
            trend_prior = pd.DataFrame(0.0, index=df.index, columns=df.columns)
        df_detrended = df - trend_prior

        # Adaptive Fourier mode: detect dominant periods with FFT, then augment
        # regressors with period-specific Fourier features.
        self.detected_seasonal_periods = None
        self._adaptive_n_obs = None
        self._adaptive_reference_index = None
        self._adaptive_step_days = float(
            df.index.to_series().diff().median() / pd.Timedelta(days=1)
        )
        self._seasonal_offset = None
        if seasonality_params.get('datepart_method') == 'adaptive_fourier':
            try:
                fft_model = FFT(n_harm=None, detrend='linear')
                # Interpolate rather than drop gap rows: dropping them shortens the
                # series, so periods would no longer be in observations of df.index.
                observed_columns = df_detrended.notna().any(axis=0)
                fft_frame = df_detrended.loc[:, observed_columns].interpolate(
                    method='linear', limit_direction='both', axis=0
                )
                fft_input = fft_frame.to_numpy(dtype=float)
                n_observed_rows = int(df_detrended.notna().any(axis=1).sum())
                if n_observed_rows >= 14 and np.isfinite(fft_input).all():
                    fft_model.fit(fft_input)
                    detected = fft_model.detect_dominant_periods(
                        min_period=3, max_periods=5, power_threshold=0.1
                    )
                    detected = self._refine_detected_periods(
                        fft_input, detected, self._common_fourier_periods(df.index)
                    )
                else:
                    detected = []

                if detected:
                    adaptive_features = build_adaptive_fourier_features(
                        df.index,
                        detected,
                        max_order=12,
                        n_obs=len(df.index),
                        t=observation_positions(df.index, df.index),
                    )
                    # set only once the build succeeded, so the except below
                    # never leaves forecast-time state for features not used
                    self.detected_seasonal_periods = detected
                    self._adaptive_n_obs = len(df.index)
                    self._adaptive_reference_index = df.index
                    if regressor is not None:
                        regressor = pd.concat([regressor, adaptive_features], axis=1)
                    else:
                        regressor = adaptive_features
                    # 'simple_3' includes an unscaled epoch (Julian date) column that
                    # stalls linear solvers and can fold trend into seasonality.
                    # One dominant peak can hide weaker weekly/yearly cycles under the
                    # power threshold, so keep the generic Fourier terms in that case.
                    seasonality_params['datepart_method'] = (
                        'recurring' if len(detected) >= 2 else 'common_fourier'
                    )
                else:
                    seasonality_params['datepart_method'] = 'common_fourier'
            except Exception:
                seasonality_params['datepart_method'] = 'common_fourier'

        model = DatepartRegressionTransformer(**seasonality_params)
        regressor_full = regressor
        df_fit = df_detrended.dropna(how='all')
        if df_fit.empty:
            df_fit = df_detrended
        regressor_fit = None
        if regressor_full is not None:
            regressor_fit = regressor_full.loc[df_fit.index]
        model.fit(df_fit, regressor=regressor_fit)
        residual = model.transform(df_detrended, regressor=regressor_full)
        seasonal_total = df_detrended - residual

        holiday_component = pd.DataFrame(0.0, index=df.index, columns=df.columns)
        seasonal_component = seasonal_total
        holiday_coefficients = {col: {} for col in df.columns}
        holiday_splash_impacts = {col: {} for col in df.columns}

        if holiday_columns:
            # Zero only holiday columns; adaptive Fourier columns are seasonality.
            zero_regressor = regressor.copy()
            zero_regressor.loc[:, holiday_columns] = 0.0
            zeros_df = pd.DataFrame(0.0, index=df.index, columns=df.columns)
            try:
                baseline_pred = model.inverse_transform(
                    zeros_df, regressor=zero_regressor
                )
                seasonal_component = baseline_pred
                holiday_component = seasonal_total - seasonal_component

                # Detect splash/bridge days: days with holiday impact but not in core holiday list
                # Splash days are typically adjacent to core holidays with reduced impact
                for col in df.columns:
                    holiday_series = holiday_component[col]
                    significant_impacts = holiday_series[abs(holiday_series) > 1e-9]
                    for date, impact in significant_impacts.items():
                        # This will be refined by checking against core holiday dates
                        # For now, store all non-zero holiday impacts
                        # The core vs. splash distinction will be made during template building
                        holiday_splash_impacts[col][pd.Timestamp(date)] = float(impact)

            except Exception as exc:
                warnings.warn(
                    f"Failed to isolate holiday contribution during seasonality fit: {exc}",
                    RuntimeWarning,
                )
                holiday_component = pd.DataFrame(
                    0.0, index=df.index, columns=df.columns
                )
                seasonal_component = seasonal_total
            holiday_coefficients = self._solve_holiday_coefficients(
                regressor[holiday_columns], holiday_component
            )

        # The regression intercept carries the series level; move it to the
        # residual so trend (not seasonality) owns the level.
        seasonal_offset = seasonal_component.mean().fillna(0.0)
        seasonal_component = seasonal_component - seasonal_offset
        residual = residual + seasonal_offset + trend_prior
        self._seasonal_offset = seasonal_offset

        strength = self._compute_seasonality_strength(df, residual, seasonal_component)
        return (
            residual,
            seasonal_component,
            strength,
            model,
            holiday_component,
            holiday_coefficients,
            holiday_splash_impacts,
        )

    @staticmethod
    def _estimate_seasonality_adjusted_trend(df, level_shift_dates=None):
        """Linear trend (plus steps) from one joint least-squares fit with weekly/yearly Fourier terms.

        Fitting the slope alongside periodic terms keeps seasonality out of the
        slope and the slope out of seasonality. Steps at known level-shift dates
        stop a shift from inflating the slope. Yearly terms are only included with
        1.5+ years of history; with less, a ramp and a yearly cycle are not
        separable and the ambiguity is attributed to trend.

        Returns the trend+step part of the fit only (no intercept matters, since
        the seasonal fit's mean is moved back to the residual anyway).
        """
        trend = pd.DataFrame(0.0, index=df.index, columns=df.columns)
        if len(df.index) < 14 or not isinstance(df.index, pd.DatetimeIndex):
            return trend
        days = np.asarray((df.index - df.index[0]) / pd.Timedelta(days=1), dtype=float)
        span_days = days[-1]
        if span_days <= 0:
            return trend
        base_columns = [np.ones_like(days), days / span_days]
        seasonal_columns = []
        if np.median(np.diff(days)) < 7:
            seasonal_columns.append(fourier_series(days, p=7, n=3))
        if span_days >= 548:
            seasonal_columns.append(fourier_series(days, p=365.25, n=6))
        # Interpolation only feeds this estimate; all-NaN series get no trend.
        values = (
            df.interpolate(limit_direction='both').fillna(0.0).to_numpy(dtype=float)
        )
        # Series sharing a set of step positions share one design matrix.
        level_shift_dates = level_shift_dates or {}
        groups = {}
        for position, col in enumerate(df.columns):
            step_positions = df.index.searchsorted(
                pd.DatetimeIndex(level_shift_dates.get(col, []))
            )
            step_key = tuple(
                sorted({int(p) for p in step_positions if 0 < p < len(df.index)})
            )
            groups.setdefault(step_key, []).append(position)
        for step_key, positions in groups.items():
            step_columns = [
                (np.arange(len(df.index)) >= p).astype(float) for p in step_key
            ]
            trend_design = np.column_stack(base_columns + step_columns)
            design = np.column_stack([trend_design] + seasonal_columns)
            beta, _, _, _ = np.linalg.lstsq(design, values[:, positions], rcond=None)
            n_trend = trend_design.shape[1]
            trend.iloc[:, positions] = trend_design @ beta[:n_trend]
        return trend

    def _compute_seasonality_strength(self, original_df, residual_df, seasonal_df):
        strength = {}
        for col in original_df.columns:
            y = original_df[col].to_numpy(dtype=float)
            resid = residual_df[col].to_numpy(dtype=float)
            seasonal = seasonal_df[col].to_numpy(dtype=float)
            mask = ~(np.isnan(y) | np.isnan(resid) | np.isnan(seasonal))
            if mask.sum() < 2:
                strength[col] = 0.0
                continue
            y_clean = y[mask]
            resid_clean = resid[mask]
            seasonal_clean = seasonal[mask]
            total_var = np.var(y_clean)
            resid_var = np.var(resid_clean)
            r_squared = (
                0.0 if total_var == 0 else max(0.0, min(1.0, 1 - resid_var / total_var))
            )
            if len(seasonal_clean) > 1:
                corr = self._safe_correlation(y_clean, seasonal_clean)
                corr_strength = max(0.0, corr**2) if np.isfinite(corr) else 0.0
            else:
                corr_strength = 0.0
            variance_ratio = (
                0.0 if total_var == 0 else min(1.0, np.var(seasonal_clean) / total_var)
            )
            combined = 0.6 * r_squared + 0.3 * corr_strength + 0.1 * variance_ratio
            strength[col] = max(0.0, min(1.0, combined))
        return strength

    def _estimate_seasonality_profile(self, seasonal_series, series_scale):
        """
        Estimate relative strength of weekly, yearly, and detected periodic signatures.

        Parameters
        ----------
        seasonal_series : pd.Series
            Estimated seasonal component for a single series.
        series_scale : float
            Standard deviation of the original series used for normalization.

        Returns
        -------
        dict
            Dictionary containing combined, weekly, yearly, and optional
            `period_{n}` strength estimates when adaptive Fourier periods are available.
        """
        if series_scale is None or not np.isfinite(series_scale) or series_scale == 0:
            series_scale = 1.0

        if not isinstance(seasonal_series, pd.Series):
            seasonal_series = pd.Series(seasonal_series, index=self.date_index)
        seasonal_series = seasonal_series.astype(float)

        valid = seasonal_series.replace([np.inf, -np.inf], np.nan).dropna()
        if valid.empty:
            return {'combined': 0.0, 'weekly': 0.0, 'yearly': 0.0}

        combined_strength = float(np.nanstd(valid)) / series_scale

        weekly_strength = 0.0
        if valid.size >= 7:
            weekly_groups = valid.groupby(valid.index.dayofweek).mean()
            if len(weekly_groups) > 1:
                weekly_strength = float(np.nanstd(weekly_groups)) / series_scale

        yearly_strength = 0.0
        date_range_days = (
            (valid.index[-1] - valid.index[0]).days if len(valid.index) > 1 else 0
        )
        if date_range_days >= 180:
            # With few years, each day-of-year group holds 1-3 points from different
            # weekdays, so remove the weekday pattern before grouping.
            deweekly = valid - valid.groupby(valid.index.dayofweek).transform('mean')
            yearly_groups = deweekly.groupby(deweekly.index.dayofyear).mean()
            if len(yearly_groups) > 1:
                yearly_strength = float(np.nanstd(yearly_groups)) / series_scale

        profile = {
            'combined': combined_strength,
            'weekly': weekly_strength,
            'yearly': yearly_strength,
        }

        if self.detected_seasonal_periods:
            total_var = float(np.nanvar(valid))
            for period, _ in self.detected_seasonal_periods:
                period_int = int(round(period))
                if period_int < 2 or period_int >= len(valid):
                    continue
                groups = valid.groupby(np.arange(len(valid)) % period_int).mean()
                if len(groups) > 1:
                    period_var = float(np.nanvar(groups))
                    period_strength = period_var / (total_var + 1e-12)
                    profile[f'period_{period_int}'] = min(1.0, period_strength)

        return profile

    def _detect_seasonality_changepoints(self, df, seasonal_component):
        """Detect dates where seasonality strength changes materially over time."""
        n = len(df)
        window_size = min(365, max(60, n // 3))
        stride = max(1, window_size // 2)

        changepoints = {}
        for col in df.columns:
            strengths = []
            dates = []
            for start in range(0, n - window_size, stride):
                end = start + window_size
                window_df = df.iloc[start:end]
                window_seasonal = seasonal_component.iloc[start:end]
                window_residual = window_df - window_seasonal
                strength = self._compute_seasonality_strength(
                    window_df[[col]], window_residual[[col]], window_seasonal[[col]]
                )
                strengths.append(strength.get(col, 0.0))
                dates.append(df.index[start + window_size // 2])

            col_cps = []
            for i in range(1, len(strengths)):
                prev_strength = strengths[i - 1]
                curr_strength = strengths[i]
                abs_change = abs(curr_strength - prev_strength)
                rel_denom = max(prev_strength, curr_strength, 0.02)
                rel_change = abs_change / rel_denom
                # Require meaningful absolute and relative deltas to avoid
                # near-zero baseline windows over-triggering changepoints.
                if abs_change >= 0.03 and rel_change > 0.3:
                    col_cps.append(
                        (
                            dates[i],
                            f"strength_change_{prev_strength:.2f}_to_{curr_strength:.2f}",
                        )
                    )
            changepoints[col] = col_cps
        return changepoints

    @staticmethod
    def _infer_season_type(seasonality_profile, seasonality_changepoints):
        weekly = float((seasonality_profile or {}).get('weekly', 0.0) or 0.0)
        yearly = float((seasonality_profile or {}).get('yearly', 0.0) or 0.0)
        combined = float((seasonality_profile or {}).get('combined', 0.0) or 0.0)
        cp_count = len(seasonality_changepoints or [])

        if cp_count >= 2 and combined >= 0.005:
            return 'seasonality_changepoints'
        if cp_count == 1 and combined >= 0.005:
            return 'time_varying_seasonality'
        if weekly >= 0.01 and yearly >= 0.02:
            return 'weekly_yearly'
        if weekly >= 0.01:
            return 'weekly'
        if yearly >= 0.02:
            return 'yearly'
        return 'none'
