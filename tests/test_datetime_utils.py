from datetime import datetime
import pandas as pd
from utils.datetime_utils import create_n_month_intervals, drop_first_day_pandas


def test_create_n_month_intervals_covers_range_with_overlap():
    start = datetime(2024, 1, 1)
    stop = datetime(2024, 7, 1)
    intervals = create_n_month_intervals(start, stop, month_offset=3, overlap_days=5)

    assert intervals[0][0] == datetime(2023, 12, 27)  # start - 5 days overlap
    assert intervals[-1][1] == stop
    # intervals should chain forward without gaps in their non-overlap edges
    assert intervals[0][1] == datetime(2024, 4, 1)
    assert intervals[1][0] == datetime(2024, 4, 1) - pd.Timedelta(days=5)


def test_drop_first_day_pandas_removes_all_rows_on_first_date():
    df = pd.DataFrame(
        {"_time": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"])}
    )
    out = drop_first_day_pandas(df)
    assert list(out["_time"].dt.date.unique()) == [datetime(2024, 1, 2).date()]
