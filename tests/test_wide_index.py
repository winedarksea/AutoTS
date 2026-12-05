import pandas as pd
import pytest

from autots import AutoTS


@pytest.mark.parametrize("index_format", ["datetime", "strings", "dates", "periods"])
def test_fit_data_accepts_date_like_wide_indexes(index_format):
    dates = pd.date_range("2024-01-01", periods=24, freq="MS", name="month")
    series = pd.DataFrame({"value": range(24)}, index=dates)
    input_indexes = {
        "datetime": dates,
        "strings": dates.strftime("%Y-%m-%d"),
        "dates": pd.Index(dates.date, name=dates.name),
        "periods": dates.to_period("M"),
    }
    wide_data = series.set_axis(input_indexes[index_format]).iloc[::-1]
    original_index = wide_data.index.copy()

    model = AutoTS(forecast_length=2, num_validations=0, verbose=0)
    model.fit_data(wide_data)

    pd.testing.assert_index_equal(wide_data.index, original_index)
    assert isinstance(model.df_wide_numeric.index, pd.DatetimeIndex)
    pd.testing.assert_frame_equal(
        model.df_wide_numeric,
        series,
        check_dtype=False,
        check_index_type=False,
        check_freq=False,
    )
    assert model.used_frequency == "MS"


@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(3),
        pd.Index([1711929600, 1712016000, 1712102400]),
        pd.Index(["2024-01-01", "invalid", "2024-01-03"]),
        pd.Index(["2024-01-01", None, "2024-01-03"]),
    ],
)
def test_fit_data_rejects_invalid_wide_indexes(index):
    wide_data = pd.DataFrame({"value": [1, 2, 3]}, index=index)
    model = AutoTS(forecast_length=1, num_validations=0, verbose=0)

    with pytest.raises(ValueError):
        model.fit_data(wide_data)
