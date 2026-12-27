"""Tools for calculating forecast errors.

Some common args:
    A or actual (np.array): actuals ndim 2 (timesteps, series)
    F or forecast (np.array): forecast values ndim 2 (timesteps, series)
    ae (np.array): precalculated np.abs(A - F)
"""

import warnings
import numpy as np
import pandas as pd

# from sklearn.metrics import r2_score


def _large_counts(values, limit):
    return (
        values.dtype.itemsize == 8
        and values.size > 0
        and (int(values.max()) > limit or int(values.min()) < -limit)
    )


def _metric_difference(left, right):
    """Subtract counts without integer wraparound or rounding away small differences."""
    if left.dtype.kind in 'iu' and right.dtype.kind in 'iu':
        # Adjacent large integers can round to the same float. Subtract those
        # with Python integers first, keeping normal counts on the numeric path.
        if _large_counts(left, 2**53) or _large_counts(right, 2**53):
            return np.subtract(left, right, dtype=object).astype(float)
        return np.subtract(left, right, dtype=float)
    if left.dtype.kind in 'iu' or right.dtype.kind in 'iu':
        dtype = np.result_type(left, right, np.float64)
        return np.subtract(left, right, dtype=dtype)
    return left - right


def _metric_steps(values, last=None):
    """Time differences, optionally starting at the last training observation."""
    if values.dtype.kind in 'iu':
        if last is not None and last.dtype.kind in 'iu':
            # A difference of two steps can combine four counts. Leave room
            # for both subtractions, including mixed signed/unsigned inputs.
            limit = np.iinfo(np.int64).max // 4
            large = _large_counts(values, limit) or _large_counts(last, limit)
            series = np.concatenate([last, values], dtype=object if large else np.int64)
            return np.diff(series, axis=0)
        steps = _metric_difference(values[1:], values[:-1])
        if last is None:
            return steps
        return np.concatenate([_metric_difference(values[:1], last), steps])
    if last is not None:
        values = np.concatenate([last, values])
    return np.diff(values, axis=0)


def _observed_row_count(observed):
    """Per-column count of rows where the actual is observed (not NaN).

    Zero becomes NaN so that any mean divided by it comes out NaN, matching nanmean
    on an all-NaN column. Unobserved actuals are missing data, not zero error rows,
    so they must not enlarge the denominator of a mean.
    """
    count = np.count_nonzero(observed, axis=0)
    return np.where(count == 0, np.nan, count)


def _mean_over_observed(values, observed):
    """Per-column mean of values taken only over rows where observed is True.

    Uses np.sum, not nansum, at observed rows: a NaN forecast there must still propagate
    to NaN as the original np.mean did, rather than being silently dropped.
    """
    return np.sum(np.asarray(values), axis=0, where=observed) / _observed_row_count(observed)


def symmetric_mean_absolute_percentage_error(actual, forecast):
    """Expect two, 2-D numpy arrays of forecast_length * n series.
    Allows NaN in actuals, and corresponding NaN in forecast, but not unmatched NaN in forecast
    Also doesn't like zeroes in either forecast or actual - results in poor error value even if forecast is accurate

    Returns a 1-D array of results in len n series

    Args:
        actual (numpy.array): known true values
        forecast (numpy.array): predicted values

    References:
        https://en.wikipedia.org/wiki/Symmetric_mean_absolute_percentage_error
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        smape = (
            np.nansum((abs(forecast - actual) / (abs(forecast) + abs(actual))), axis=0)
            * 200
        ) / np.count_nonzero(~np.isnan(actual), axis=0)
    return smape


def mean_absolute_error(A, F):
    """Expects two, 2-D numpy arrays of forecast_length * n series.

    Returns a 1-D array of results in len n series

    Args:
        A (numpy.array): known true values
        F (numpy.array): predicted values
    """
    mae_result = abs(A - F)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mae_result = np.nanmean(mae_result, axis=0)
    return mae_result


def median_absolute_error(A, F):
    """Expects two, 2-D numpy arrays of forecast_length * n series.

    Returns a 1-D array of results in len n series

    Args:
        A (numpy.array): known true values
        F (numpy.array): predicted values
    """
    mae_result = abs(A - F)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mae_result = np.nanmedian(mae_result, axis=0)
    return mae_result


def mean_absolute_differential_error(A, F, order: int = 1, df_train=None, scaler=None):
    """Expects two, 2-D numpy arrays of forecast_length * n series.

    Returns a 1-D array of results in len n series

    Args:
        A (numpy.array): known true values
        F (numpy.array): predicted values
        order (int): order of differential
        df_train (np.array): if provided, uses this as starting point for first diff step.
            Tail(1) must be most recent historical point before forecast.
            Must be numpy Array not DataFrame.
            Highly recommended if using this as the sole optimization metric.
            Without, it is an "unanchored" shape fitting metric.
            This will also allow this to work on forecast_length = 1 forecasts
        scaler (np.array): if provided, metrics are scaled by this. 1d array of shape (num_series,)
    """
    # scaler = np.mean(A, axis=0)  # debate over whether to make this scaled
    if df_train is not None:
        last_of_array = np.nan_to_num(
            df_train[df_train.shape[0] - 1 : df_train.shape[0],]
        )
        # last_of_array = df_train.tail(1).fillna(0).to_numpy()
        # assigning to new because I'm paranoid about overwrite existing objects
        lA = np.concatenate([last_of_array, A])
        lF = np.concatenate([last_of_array, F])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            if scaler is None:
                return np.nanmean(
                    abs(np.diff(lA, order, axis=0) - np.diff(lF, order, axis=0)), axis=0
                )
            else:
                return (
                    np.nanmean(
                        abs(np.diff(lA, order, axis=0) - np.diff(lF, order, axis=0)),
                        axis=0,
                    )
                    / scaler
                )
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            if scaler is None:
                return np.nanmean(
                    abs(np.diff(A, order, axis=0) - np.diff(F, order, axis=0)), axis=0
                )
            else:
                return (
                    np.nanmean(
                        abs(np.diff(A, order, axis=0) - np.diff(F, order, axis=0)),
                        axis=0,
                    )
                    / scaler
                )


def _made(diff_A, diff_F, scaler=None):
    """Version with some values precomputed at higher level."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        if scaler is None:
            return np.nanmean(abs(diff_A - diff_F), axis=0)
        else:
            return (
                np.nanmean(
                    abs(diff_A - diff_F),
                    axis=0,
                )
                / scaler
            )


def pinball_loss(A, F, quantile):
    """Bigger is bad-er."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        pl = np.where(A >= F, quantile * (A - F), (1 - quantile) * (F - A))
        result = np.nanmean(pl, axis=0)
    return result


def scaled_pinball_loss(A, F, df_train, quantile):
    """Scaled pinball loss.

    Args:
        A (np.array): actual values
        F (np.array): forecast values
        df_train (np.array): values of historic data for scaling
        quantile (float): which bound of upper/lower forecast this is
    """
    # scaler = df_train.tail(1000).diff().abs().mean(axis=0)
    # scaler = np.abs(np.diff(df_train[-1000:], axis=0)).mean(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        scaler = default_scaler(df_train)
    pl = pinball_loss(A=A, F=F, quantile=quantile)
    # for those cases where an entire series is NaN...
    # if any(np.isnan(pl)):
    #     pl[np.isnan(pl)] = np.nanmax(pl)
    return pl / scaler


def root_mean_square_error(actual, forecast):
    """Expects two, 2-D numpy arrays of forecast_length * n series.

    Returns a 1-D array of results in len n series

    Args:
        actual (numpy.array): known true values
        forecast (numpy.array): predicted values
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rmse_result = np.sqrt(np.nanmean(((actual - forecast) ** 2), axis=0))
    return rmse_result


def containment(lower_forecast, upper_forecast, actual):
    """Fraction of non-NaN actuals that fall inside [lower_forecast, upper_forecast], per column.

    NaN actuals are excluded from numerator and denominator. A column with no non-NaN
    actuals returns NaN, as mae and smape do.

    Returns a 1-D array of results in len n series

    Args:
        actual (numpy.array): known true values
    """
    observed = ~np.isnan(actual)
    inside = (upper_forecast >= actual) & (lower_forecast <= actual)
    return _mean_over_observed(inside, observed)


def contour(A, F):
    """A measure of how well the actual and forecast follow the same pattern of change.
    *Note:* If actual values are unchanging, will match positive changing forecasts.
    This is faster, and because if actuals are a flat line, contour probably isn't a concern regardless.

    # bluff tops follow the shape of the river below, at different elevation

    Expects two, 2-D numpy arrays of forecast_length * n series
    Returns a 1-D array of results in len n series

    Differences touching a missing actual are excluded.

    Concat the last row of history to head of both A and F (req for 1 step)

    Args:
        A (numpy.array): known true values
        F (numpy.array): predicted values
    """

    return _precomp_contour(np.diff(A, axis=0), np.diff(F, axis=0))


def _precomp_contour(diff_A, diff_F):
    """Compare directions only where both endpoints of the actual change exist."""
    return _mean_over_observed((diff_A >= 0) == (diff_F > 0), ~np.isnan(diff_A))


def threshold_loss(actual, forecast, threshold, penalty_threshold=None):
    """Run once for overestimate then again for underestimate. Add both for combined view.

    Args:
        actual/forecast: 2D wide style data DataFrame or np.array
        threshold: (0, 2), 0.9 (penalize 10% and greater underestimates) and 1.1 (penalize overestimate over 10%)
        penalty_threshold: defaults to same as threshold, adjust strength of penalty
    """
    if penalty_threshold is None:
        penalty_threshold = threshold
    actual_threshold = actual * threshold
    abs_err = abs(actual - forecast)
    ls = np.where(
        actual_threshold >= forecast,
        (1 / penalty_threshold) * abs_err,
        penalty_threshold * abs_err,
    )
    return np.nanmean(ls, axis=0)


def mda(A, F):
    """A measure of how well the actual and forecast follow the same pattern of change.
    Expects two, 2-D numpy arrays of forecast_length * n series
    Returns a 1-D array of results in len n series

    NaNs diffs are filled with 0, essentially equiavelent to assuming a forward fill of NaN

    Concat the last row of history to head of both A and F (req for 1 step)

    Args:
        A (numpy.array): known true values
        F (numpy.array): predicted values
    """

    X = np.nan_to_num(np.diff(A, axis=0))
    Y = np.nan_to_num(np.diff(F, axis=0))
    # n rows give n - 1 changes, so dividing by n would cap a perfect score below 1
    return np.sum(np.sign(X) == np.sign(Y), axis=0) / X.shape[0]


def rps(predictions, observed):
    """Vectorized version of Ranked Probability Score.
    A lower value is a better score.
    From: Colin Catlin, https://syllepsis.live/2022/01/22/ranked-probability-score-in-python/

    Args:
        predictions (pd.DataFrame): each column is an outcome category, with values as the 0 to 1 probability of that category
        observed (pd.DataFrame): each column is an outcome category, with values of 0 OR 1 with 1 being that category occurred
    """
    ncat = predictions.shape[1] - 1
    return (
        np.sum(
            (np.cumsum(predictions, axis=1) - np.cumsum(observed, axis=1)) ** 2, axis=1
        )
        / ncat
    )


def rmse(sqe):
    """Accepting squared error already calculated"""
    return np.sqrt(np.nanmean(sqe, axis=0))


def mae(ae):
    """Accepting abs error already calculated"""
    return np.nanmean(ae, axis=0)


def medae(ae, nan_flag=True):
    """Accepting abs error already calculated"""
    if nan_flag:
        return np.nanmedian(ae, axis=0)
    else:
        return np.median(ae, axis=0)


def smape(actual, forecast, ae, nan_flag=True):
    """Accepting abs error already calculated"""
    # some versions you see * 100 then / () /2 instead of 200
    # actual == forecast == 0 is a perfect point: zero error, not 0/0 = NaN (which
    # made a perfect forecast unscorable on zero-heavy series when nan_flag=False)
    denominator = np.abs(forecast) + np.abs(actual)
    inner = np.divide(
        ae,
        denominator,
        out=np.zeros(np.shape(ae), dtype=float),
        where=denominator != 0,
    )
    # NaN actuals still propagate: NaN != 0 is True, so those points divide to NaN
    if nan_flag:
        # handle fully nan actuals
        div = _observed_row_count(~np.isnan(actual))
        return (np.nansum(inner, axis=0) * 200) / div
    else:
        return (np.sum(inner, axis=0) * 200) / actual.shape[0]


def _spl(A, F, quantile, scaler):
    """Accepting scaler already calculated"""
    return (
        np.nanmean(
            np.where(A >= F, quantile * (A - F), (1 - quantile) * (F - A)), axis=0
        )
        / scaler
    )


def spl(precomputed_spl, scaler):
    """Accepting most of it already calculated"""
    return np.nanmean(precomputed_spl, axis=0) / scaler


def msle(full_errors, ae, le, nan_flag=True):
    """input is array of y_pred - y_true to over-penalize underestimate.
    Use instead y_true - y_pred to over-penalize overestimate.
    AE used here for the log just to avoid divide by zero warnings (values aren't used either way)
    """
    if nan_flag:
        return np.nanmean(np.where(full_errors > 0, le, ae), axis=0)
    else:
        return np.mean(np.where(full_errors > 0, le, ae), axis=0)


def oda(A, F, last_of_array):
    """Origin Directional Accuracy, the accuracy of growth or decline relative to most recent data."""
    direction_matches = np.sign(F - last_of_array) == np.sign(A - last_of_array)
    return _mean_over_observed(direction_matches, ~np.isnan(A))


def qae(ae, q=0.9, nan_flag=True):
    """Return the q quantile of the errors per series.
    np.nans count as smallest values and will push more values into the exclusion group.
    """
    if nan_flag:
        return np.quantile(np.nan_to_num(ae), q, axis=0)
    else:
        return np.quantile(ae, q, axis=0)


def mqae(ae, q=0.85, nan_flag=True):
    """Return the mean of errors less than q quantile of the errors per series.
    np.nans count as largest values, and so are removed as part of the > q group.
    """
    if ae.shape[0] <= 1:
        vals = ae
    else:
        qi = int(ae.shape[0] * q)
        qi = qi if qi > 1 else 1
        vals = np.partition(ae, qi, axis=0)[:qi]
    if nan_flag:
        return np.nanmean(vals, axis=0)
    else:
        return np.mean(vals, axis=0)


def mlvb(A, F, last_of_array):
    """Mean last value baseline, the % difference of forecast vs last value naive forecast.
    Does poorly with near-zero values.

    Args:
        A (np.array): actuals
        F (np.array): forecast values
        last_of_array (np.array): the last row of the historic training data, most recent values
    """
    a_diff = A - last_of_array
    a_diff[a_diff == 0] = np.nan
    return np.nanmean(np.abs((A - F) / a_diff), axis=0)


def dwae(A, F, last_of_array):
    """Direcitonal Weighted Absolute Error, the accuracy of growth or decline relative to most recent data."""
    # plus one to assure squared errors are bigger in the case of 0 to 1
    return np.nanmean(
        np.where(
            np.sign(F - last_of_array) == np.sign(A - last_of_array),
            np.abs(A - F),
            (np.abs(A - F) + 1) ** 2,
        ),
        axis=0,
    )


def linearity(arr):
    """Score perecentage of a np.array with linear progression, along the index (0) axis."""
    ar_len = arr.shape[0]
    # can't tell on data less than 3 data points
    if ar_len < 3:
        return np.ones((arr.shape[1]))
    else:
        return 1 - np.count_nonzero(np.diff(arr, n=2, axis=0), axis=0) / (
            arr.shape[0] - 2
        )


def smoothness(arr):
    """A gradient measure of linearity, where 0 is linear and larger values are more volatile."""
    # return np.mean(np.abs(np.diff(arr, n=2, axis=0)), axis=0) # linear smallest, massive jumps biggest
    # return np.abs(np.mean(np.diff(arr, n=2, axis=0), axis=0))  # favors linear and also sine wave types, suspectible to large but self-canceling
    return _smoothness_from_steps(np.diff(arr, axis=0))


def _smoothness_from_steps(steps):
    if steps.shape[0] > 1:
        steps = np.diff(steps, axis=0)
    if steps.dtype == object:
        steps = steps.astype(float)
    return np.log1p(np.mean(np.abs(steps), axis=0).round(12))


def wasserstein(F, A):
    """This version has sorting, which is perhaps less relevant on average than the unsorted.

    NaN actuals are unobserved: the forecast is masked at the same positions, and sorted
    ranks past the observed count are excluded. Otherwise NaN sorts last and the actual
    cumsum plateaus while the forecast cumsum keeps growing, so a perfect forecast scores > 0.
    """
    observed = ~np.isnan(A)
    # Step 1: Sort each column (perhaps a bit slow), is smallest to largest by default
    # NaN sorts to the end, so the observed values of both occupy the same leading ranks
    sorted_P = np.sort(np.where(observed, F, np.nan), axis=0)
    sorted_A = np.sort(A, axis=0)

    # Step 2: Compute cumulative sums
    cumsum_P = np.cumsum(sorted_P, axis=0)
    cumsum_A = np.nancumsum(sorted_A, axis=0)

    # Step 3: Compute L1 distance between cumulative sums, over observed ranks only
    return _mean_over_observed(np.abs(cumsum_P - cumsum_A), ~np.isnan(sorted_A))


def unsorted_wasserstein(F, A):
    """Also known as earth moving distance.

    Forecast is zeroed at unobserved actual positions (NaN actuals contribute nothing
    to nancumsum), and those rows are excluded from the mean.
    """
    return precomp_wasserstein(F, np.nancumsum(A, axis=0), observed=~np.isnan(A))


def precomp_wasserstein(F, cumsum_A, observed=None):
    """Unsorted wasserstein with cumsum_A precomputed as np.nancumsum(A, axis=0).

    observed (bool array, same shape as F, True where actual is not NaN). None means no NaN.
    """
    if observed is None:
        cumsum_P = np.cumsum(F, axis=0)
        return np.mean(np.abs(cumsum_P - cumsum_A), axis=0)
    cumsum_P = np.cumsum(np.where(observed, F, 0.0), axis=0)
    return _mean_over_observed(np.abs(cumsum_P - cumsum_A), observed)


def _gaussian_kernel(x, data, bandwidth):
    """Compute Gaussian kernel values of data over x."""
    # Reshape x and data for broadcasting
    x = x[:, np.newaxis, np.newaxis]
    return np.exp(-0.5 * ((x - data) / bandwidth) ** 2) / (
        bandwidth * np.sqrt(2 * np.pi)
    )


def kl_divergence(p, q, epsilon=1e-10):
    """Compute KL Divergence between two distributions."""
    p += epsilon
    q += epsilon
    return np.sum(p * np.log(p / q), axis=0)


def _empirical_distribution(data, values):
    """Compute empirical distribution of data over given values."""
    return (
        np.array([(data == v).sum(axis=0) for v in values], dtype=float) / data.shape[0]
    )


def kde(actuals, forecasts, bandwidth, x):
    # Compute empirical distribution for actuals over x
    # x = np.arange(0, 10, 0.1)  # Adjusted range for Poisson values and continuous forecasts
    # p = _empirical_distribution(actuals, x)

    # Compute KDE for forecasts over x
    p = _gaussian_kernel(x, actuals, bandwidth).sum(axis=1)
    p /= p.sum(axis=0, keepdims=True)
    q = _gaussian_kernel(x, forecasts, bandwidth).sum(axis=1)
    q /= q.sum(axis=0, keepdims=True)
    return p, q


def kde_kl_distance(F, A, bandwidth=0.5, x=None):
    """Distribution loss by means of KDE and KL Divergence."""
    if x is None:
        combined_data = np.concatenate([A, F])
        x_min = combined_data.min() - 1
        x_max = combined_data.max() + 1
        x = np.linspace(x_min, x_max, 1000)
    p, q = kde(A, F, bandwidth=bandwidth, x=x)
    return kl_divergence(p, q)


def chi_squared_hist_distribution_loss(F, A, bins="auto", plot=False):
    """Distribution loss, chi-squared distance from histograms."""
    cols = F.shape[1]
    results = []
    # I haven't yet found a way to vectorize histograms
    for i in range(cols):
        current_series = F[:, i]
        current_actuals = A[:, i]
        hist_A, bin_edges = np.histogram(current_actuals, bins=bins)
        hist_P, _ = np.histogram(current_series, bins=bin_edges)
        # Normalize the histograms to make them distributions, unnecessary except NaN in actuals
        norm_A = hist_A / (np.sum(hist_A) + 1e-10)
        norm_P = hist_P / (np.sum(hist_P) + 1e-10)
        results.append(np.sum((norm_A - norm_P) ** 2 / (norm_A + norm_P + 1e-10)))
        if plot:
            import matplotlib.pyplot as plt

            bin_width = bin_edges[1] - bin_edges[0]
            plt.bar(
                bin_edges[:-1],
                norm_P,
                align='edge',
                width=bin_width,
                alpha=0.5,
                label='forecast',
                color='blue',
            )
            plt.bar(
                bin_edges[:-1],
                norm_A,
                align='edge',
                width=bin_width,
                alpha=0.5,
                label='history',
                color='red',
            )
            plt.title('Histogram Comparison')
            plt.xlabel('Value')
            plt.ylabel('Frequency')
            plt.show()

    return np.array(results)


def default_scaler(df_train):
    # need to handle zeroes to prevent div 0 errors.
    # this will tend to make that series irrelevant to the overall evaluation
    scaler = np.nanmean(np.abs(_metric_steps(np.asarray(df_train[-100:]))), axis=0)
    fill_val = np.nanmax(scaler)
    fill_val = fill_val if fill_val > 0 else 1
    scaler[scaler == 0] = fill_val
    scaler[np.isnan(scaler)] = fill_val
    return scaler


def numpy_ffill(arr):
    """Fill np.nan forward down the zero axis."""
    mask = np.isnan(arr)
    idx = np.where(~mask, np.arange(mask.shape[0])[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return arr[idx, np.arange(idx.shape[1])]


def array_last_val(arr):
    return np.nan_to_num(numpy_ffill(arr[-100:].copy())[-1:, :])


def _custom_metric_accepts_bounds(custom_metric):
    """True if custom_metric can take upper_forecast/lower_forecast keywords.

    Bounds are opt-in by signature so existing four-argument metrics keep working.
    Class instances are inspected through their __call__.
    """
    import inspect

    try:
        params = inspect.signature(custom_metric).parameters
    except (TypeError, ValueError):
        return False
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return "upper_forecast" in params and "lower_forecast" in params


def full_metric_evaluation(
    A,
    F,
    upper_forecast,
    lower_forecast,
    df_train,
    prediction_interval,
    columns=None,
    scaler=None,
    return_components=False,
    cumsum_A=None,
    diff_A=None,
    last_of_array=None,
    custom_metric=None,
    **kwargs,
):
    """Create a pd.DataFrame of metrics per series given actuals, forecast, and precalculated errors.
    There are some extra args which are precomputed metrics for efficiency in loops, don't worry about them.

    Args:
        A (np.array): array or df of actuals
        F (np.array): array or df of forecasts
        return_components (bool): if True, return tuple of detailed errors
        custom metric (callable): a function to generate a custom metric. Expects func(A, F, df_train, prediction_interval) where the first three are np arrays of wide style 2d.
            If its signature names upper_forecast and lower_forecast (or takes **kwargs), the interval bounds are also passed as those keywords.
    """
    # THIS IS USED IN AMFM so try to modify without changing inputs and outputs
    # arrays are faster for math than pandas dataframes
    A = np.asarray(A)
    F = np.asarray(F)
    lower_forecast = np.asarray(lower_forecast)
    upper_forecast = np.asarray(upper_forecast)
    if df_train is None:
        df_train = A
    df_train = np.asarray(df_train)

    # reuse this in several metrics so precalculate
    full_errors = _metric_difference(F, A)
    full_mae_errors = np.abs(full_errors)
    squared_errors = full_errors**2

    # np.where(A >= F, quantile * (A - F), (1 - quantile) * (F - A))
    # prediction_interval is central: 0.8 scores upper as q0.9 and lower as q0.1
    tail_probability = (1 - prediction_interval) / 2
    upper_diff = _metric_difference(A, upper_forecast)
    upper_pl = np.where(
        upper_diff >= 0,
        (1 - tail_probability) * upper_diff,
        tail_probability * -1 * upper_diff,
    )
    low_diff = _metric_difference(A, lower_forecast)
    lower_pl = np.where(
        low_diff >= 0,
        tail_probability * low_diff,
        (1 - tail_probability) * -1 * low_diff,
    )

    # calculate scaler once
    if scaler is None:
        scaler = default_scaler(df_train)

    log_errors = np.log1p(full_mae_errors)

    if last_of_array is None:
        last_of_array = array_last_val(df_train)
    else:
        last_of_array = np.asarray(last_of_array)
    # Use the same precision on both sides of temporal and cumulative metrics.
    # Keep original integers for exact differences and preserve callback inputs.
    actual, forecast = A, F
    integer_actual = actual.dtype.kind in 'iu'
    integer_forecast = forecast.dtype.kind in 'iu'
    if integer_actual or integer_forecast or last_of_array.dtype.kind in 'iu':
        dtype = np.result_type(actual, forecast, last_of_array, np.float64)
        A = actual.astype(dtype, copy=False)
        F = forecast.astype(dtype, copy=False)
        # Caches computed before promotion can wrap or lose small changes.
        if integer_actual or (diff_A is not None and np.asarray(diff_A).dtype != dtype):
            diff_A = None
        if cumsum_A is not None and np.asarray(cumsum_A).dtype != dtype:
            cumsum_A = None

    # Use the original counts only when both series are integral. Mixing
    # exact and rounded training anchors can penalize a perfect forecast.
    counts = integer_actual and integer_forecast
    temporal_A, temporal_F = (actual, forecast) if counts else (A, F)
    if diff_A is None:
        diff_A = _metric_steps(temporal_A, last_of_array)
    diff_F = _metric_steps(temporal_F, last_of_array)

    smoothness_score = _smoothness_from_steps(diff_F)
    if counts and last_of_array.dtype.kind in 'iu':
        # Subtract steps before conversion. Independently rounding two large
        # steps (or their cumulative magnitudes) can hide a one-count error.
        made = np.mean(np.abs(diff_A - diff_F), axis=0, dtype=float) / scaler
        delta = np.abs(diff_F) - np.abs(diff_A)
        dwd = np.mean(np.abs(np.cumsum(delta, axis=0, dtype=float)), axis=0)
        contour_score = np.mean((diff_A >= 0) == (diff_F > 0), axis=0)
    else:
        made = _made(diff_A, diff_F, scaler=scaler)
        dwd = unsorted_wasserstein(np.abs(diff_F), np.abs(diff_A))
        contour_score = _precomp_contour(diff_A, diff_F)

    # test for NaN, this allows faster calculations if no nan
    nan_flag = np.isnan(np.min(full_errors))
    # print(f"NaN Flag value is {nan_flag}")
    # actual is observed where not NaN; means below divide by these rows only
    observed = ~np.isnan(A)
    observed_row_count = _observed_row_count(observed)

    if integer_actual:
        # Mixed int64/uint64 comparisons can round away a one-count miss.
        coverage = np.mean((upper_diff <= 0) & (low_diff >= 0), axis=0)
    else:
        coverage = containment(lower_forecast, upper_forecast, actual)

    if counts:
        # Accumulate the differences before large prefixes lose precision.
        distance = np.mean(np.abs(np.cumsum(full_errors, axis=0)), axis=0)
    else:
        if cumsum_A is None:
            cumsum_A = np.nancumsum(A, axis=0)
        distance = precomp_wasserstein(F, cumsum_A, observed=observed)

    # mean aggregate error, sum across all series, per timestamp then averaged
    if nan_flag:
        # a timestamp where every actual is unobserved has no error, so it is not a zero row
        all_unobserved_rows = ~np.any(observed, axis=1)
        timestamp_error_sums = np.where(
            all_unobserved_rows, np.nan, np.nansum(full_errors, axis=1)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mage = np.nanmean(np.abs(timestamp_error_sums))
    else:
        mage = np.mean(np.abs(np.sum(full_errors, axis=1)))

    # mean absolute temporal error, sum of error across time for one series
    if nan_flag:
        mate = np.abs(np.nansum(full_errors, axis=0))
    else:
        mate = np.abs(np.sum(full_errors, axis=0))
    # possibly temporary
    if nan_flag:
        matse_scale = np.nansum(np.abs(A), axis=0)
    else:
        matse_scale = np.sum(np.abs(A), axis=0)
    matse_scale[matse_scale == 0] = 1
    matse = mate / matse_scale

    direc_sign = np.sign(_metric_difference(temporal_F, last_of_array)) == np.sign(
        _metric_difference(temporal_A, last_of_array)
    )
    weights = np.geomspace(1, 10, full_mae_errors.shape[0])[:, np.newaxis]
    oda_result = np.sum(direc_sign, axis=0) / observed_row_count
    # calculate 'u' shaped weighting for uwmae
    u_weights = np.ones_like(weights)
    frac_shape = F.shape[0] * 0.1
    first_weight = 5 if frac_shape < 5 else frac_shape
    u_weights[0, :] = first_weight
    u_weights[-1, :] = first_weight * 0.5

    # over/under estimate mask
    ovm = full_errors > 0

    if custom_metric is not None:
        if _custom_metric_accepts_bounds(custom_metric):
            score = custom_metric(
                actual,
                forecast,
                df_train,
                prediction_interval,
                upper_forecast=upper_forecast,
                lower_forecast=lower_forecast,
            )
        else:
            score = custom_metric(actual, forecast, df_train, prediction_interval)
    else:
        # when no custom metric function is provided, just output zero
        score = np.zeros_like(mate)

    # note a number of these are created from my own imagination (winedarksea)
    # those are also subject to change as they are tested and refined
    result_df = pd.DataFrame(
        {
            'smape': smape(A, F, full_mae_errors, nan_flag=nan_flag),
            'mae': np.nanmean(full_mae_errors, axis=0),
            'rmse': rmse(squared_errors),
            # directional error
            # 'made': mean_absolute_differential_error(lA, lF, 1, scaler=scaler),
            'made': made,
            # aggregate error
            'mage': mage,  # Gandalf approved
            'mate': mate,  # the British version, of course
            'matse': matse,  # pronounced like the painter 'Matisse'
            'underestimate': np.nansum(np.where(~ovm, full_errors, 0), axis=0),
            'mle': msle(full_errors, full_mae_errors, log_errors, nan_flag=nan_flag),
            'overestimate': np.nansum(np.where(ovm, full_errors, 0), axis=0),
            'imle': msle(
                -full_errors,
                full_mae_errors,
                log_errors,
                nan_flag=nan_flag,
            ),
            'spl': spl(
                upper_pl + lower_pl,
                scaler=scaler,
            ),
            'containment': coverage,
            # 'contour': contour(lA, lF),
            'contour': contour_score,
            # maximum error point
            'maxe': np.max(full_mae_errors, axis=0, where=observed, initial=0),
            # origin directional accuracy
            # 'oda': np.nansum(direc_sign, axis=0) / F.shape[0],
            'oda': oda_result,
            # plus one to squared errors to assure errors in 0 to 1 are still bigger than abs error
            "dwae": np.sqrt(
                1 + np.sum(
                    np.where(direc_sign, full_mae_errors, squared_errors + 1),
                    axis=0,
                    where=observed,
                ) / observed_row_count / scaler
            ),
            # mean of values less than 85th percentile of error
            'mqae': mqae(full_mae_errors, q=0.85, nan_flag=nan_flag),
            # Endpoint weights stay tied to the forecast horizon, even with gaps.
            'ewmae': np.sum(full_mae_errors * weights, axis=0, where=observed)
            / observed_row_count,
            'uwmse': np.sum((full_mae_errors * u_weights) ** 2, axis=0, where=observed)
            / observed_row_count
            / scaler,
            'smoothness': smoothness_score,
            'wasserstein': distance / scaler,
            "dwd": dwd / scaler,  # differential wasserstein distance, pronounced "DUDE"
            "custom": score,
            # 90th percentile of error
            # here for NaN, assuming that NaN to zero only has minor effect on upper quantile
            # 'qae': qae(full_mae_errors, q=0.9, nan_flag=nan_flag),
            # mean % last value naive baseline, smaller is better
            # 'mlvb': mlvb(A=A, F=F, last_of_array=last_of_array),
            # median absolute error
            # 'medae': medae(full_mae_errors, nan_flag=nan_flag),  # median
            # variations on the mean absolute differential error
            # 'made_unscaled': mean_absolute_differential_error(lA, lF, 1),
            # 'mad2e': mean_absolute_differential_error(lA, lF, 2),
            # r2 can't handle NaN in history, also uncomment import above
            # 'r2': r2_score(A, F, multioutput="raw_values").flatten(),
            # 'correlation': pd.DataFrame(A).corrwith(pd.DataFrame(F), drop=True).to_numpy(),
        },
        index=columns,
    )
    # Empty sums and maxima would give an unobserved series a perfect score
    # and dilute both weighted and unweighted averages across series.
    if np.isnan(observed_row_count).any():
        result_df.loc[
            np.isnan(observed_row_count),
            ['mate', 'matse', 'underestimate', 'overestimate', 'maxe'],
        ] = np.nan

    if return_components:
        return (
            result_df.transpose(),
            full_mae_errors,
            squared_errors,
            upper_pl,
            lower_pl,
        )
    else:
        return result_df.transpose()
