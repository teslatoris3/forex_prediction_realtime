import pandas as pd
import pytest
from utils.clean_data import remove_sequntaial_unchanged_rows, remove_weekends


def test_remove_sequntaial_unchanged_rows_drops_long_flat_blocks():
    # 600 rows of a flat (unchanged) Open/Close block, size_limit default is 500
    flat = pd.DataFrame(
        {
            "_time": pd.date_range("2024-01-01", periods=600, freq="5min"),
            "Open": [1.1] * 600,
            "Close": [1.1] * 600,
        }
    )
    moving = pd.DataFrame(
        {
            "_time": pd.date_range("2024-02-01", periods=5, freq="5min"),
            "Open": [1.1, 1.2, 1.3, 1.4, 1.5],
            "Close": [1.1, 1.2, 1.3, 1.4, 1.5],
        }
    )
    df = pd.concat([flat, moving], ignore_index=True)

    out = remove_sequntaial_unchanged_rows(df.copy())

    assert out.shape[0] < df.shape[0]
    assert list(out["_time"]) == sorted(out["_time"])


def test_remove_sequntaial_unchanged_rows_keeps_short_flat_blocks():
    # well under size_limit, nothing should be dropped
    df = pd.DataFrame(
        {
            "_time": pd.date_range("2024-01-01", periods=10, freq="5min"),
            "Open": [1.1, 1.1, 1.1, 1.2, 1.2, 1.3, 1.3, 1.3, 1.3, 1.4],
            "Close": [1.1, 1.1, 1.1, 1.2, 1.2, 1.3, 1.3, 1.3, 1.3, 1.4],
        }
    )
    out = remove_sequntaial_unchanged_rows(df.copy(), size_limit=500)
    assert out.shape[0] == df.shape[0]


def test_remove_weekends_requires_convert_tz_false():
    # convert_tz=True path is an intentionally unfinished guard in the
    # original code (raises rather than doing tz conversion) - pinned here
    # rather than "fixed", since this is a research snapshot.
    df = pd.DataFrame({"_time": pd.date_range("2024-01-01", periods=3, freq="D")})
    with pytest.raises(ValueError):
        remove_weekends(df, convert_tz=True)


def test_remove_weekends_drops_saturday_and_sunday():
    # 2024-01-01 is a Monday
    df = pd.DataFrame({"_time": pd.date_range("2024-01-01", periods=14, freq="D")})
    out = remove_weekends(df, convert_tz=False)
    assert set(out["_time"].dt.day_name()) - {"Saturday", "Sunday"} == set(
        out["_time"].dt.day_name()
    )
    assert out.shape[0] == 10
