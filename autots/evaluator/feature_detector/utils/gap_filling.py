# -*- coding: utf-8 -*-
"""Trend-aware filling of long unobserved gaps, for level shift and trend detection."""

import numpy as np


def _robust_line(values, positions):
    """Theil-Sen slope, with residual spread and slope standard error."""
    n = len(values)
    # only well separated pairs: neighbors are mostly noise
    i, j = np.triu_indices(n, k=max(1, n // 4))
    slope = np.median((values[j] - values[i]) / (positions[j] - positions[i]))
    residual = values - slope * positions
    spread = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    slope_error = spread / max(np.sqrt(n) * np.std(positions), 1e-9)
    return slope, spread, slope_error


def bridge_long_gaps(
    df,
    observed,
    min_gap=7,
    slope_window=60,
    level_window=15,
    min_observations=14,
    step_z=3.0,
):
    """Refill runs of ``min_gap``+ unobserved points using only the observed points around them.

    Why: seasonality models have nothing to fit inside of a gap, so what they leave
    there is arbitrary, often a plateau which reads as a level shift on trending data.

    The two sides are compared after extrapolating their shared slope across the gap.
    A clear jump (``step_z`` standard errors) is kept as a step at the end of the gap.
    Otherwise the sides are joined by a straight line.

    Existing values are kept for gaps with the same level on both sides, at either
    end of the data, or without ``min_observations`` per side within ``slope_window``.

    Args:
        df (pd.DataFrame): wide data with seasonality removed
        observed (pd.DataFrame): bool, same shape, False where values are imputed
    """
    observed = observed.to_numpy(dtype=bool)
    if observed.all():
        return df
    values = df.to_numpy(dtype=float, copy=True)
    usable = observed & np.isfinite(values)
    n_rows = len(df)
    padded = np.zeros((n_rows + 2, df.shape[1]), dtype=int)
    padded[1:-1] = ~observed
    edges = np.diff(padded, axis=0)

    for col in np.flatnonzero(~observed.all(axis=0)):
        starts = np.flatnonzero(edges[:, col] == 1)
        ends = np.flatnonzero(edges[:, col] == -1)
        is_long = ends - starts >= min_gap
        for start, end in zip(starts[is_long], ends[is_long]):
            left = np.arange(max(0, start - slope_window), start)
            right = np.arange(end, min(n_rows, end + slope_window))
            left = left[usable[left, col]]
            right = right[usable[right, col]]
            if min(len(left), len(right)) < min_observations:
                continue
            fits = [_robust_line(values[side, col], side) for side in (left, right)]
            slope = (fits[0][0] + fits[1][0]) / 2
            slope_error = np.hypot(fits[0][2], fits[1][2]) / 2

            left_near, right_near = left[-level_window:], right[:level_window]
            left_level = np.median(values[left_near, col] - slope * (left_near - start))
            right_level = np.median(
                values[right_near, col] - slope * (right_near - end)
            )
            # 1.25: standard error of a median relative to a mean
            level_error = 1.25 * np.hypot(
                fits[0][1] / np.sqrt(len(left_near)),
                fits[1][1] / np.sqrt(len(right_near)),
            )
            gap = end - start
            jump_error = np.hypot(level_error, slope_error * gap)
            if abs(right_level - left_level) < step_z * jump_error:
                # no change in level for a plateau to be mistaken about
                continue
            jump = right_level - left_level - slope * gap
            if abs(jump) < step_z * jump_error:
                fill_slope = (right_level - left_level) / gap
            else:
                fill_slope = slope
            # A noise-free fill would shrink the noise scale that detection thresholds
            # are relative to, so repeat the nearest residuals, mirrored at the edge.
            texture = values[left, col] - slope * left
            texture = (texture - np.median(texture))[::-1]
            values[start:end, col] = (
                left_level + fill_slope * np.arange(gap) + np.resize(texture, gap)
            )
    return type(df)(values, index=df.index, columns=df.columns)
